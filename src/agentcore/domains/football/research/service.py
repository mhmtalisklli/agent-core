"""Domain specialist bindings and strict prospective research safeguards."""

from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from math import isfinite
from time import monotonic
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, model_validator
from sqlalchemy import select, text
from sqlalchemy.sql import ColumnElement

from agentcore.agents.registry import Agent, SchemaRegistry, typed_agent
from agentcore.contracts import AgentContext, Contract
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.repositories import FootballRepository, ObservationRow, identity
from agentcore.domains.football.research.evaluation import Evaluation, evaluate
from agentcore.domains.football.research.features import Feature, FeatureState, replay
from agentcore.domains.football.research.models import MODEL_VERSION, grid, outcome, rates
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.providers.base import ChatMessage, DataClass, ProviderError, ProviderRequest
from agentcore.providers.router import ModelRouter


class Request(Contract):
    competition: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{0,31}$")
    start: date | None = None
    end: date | None = None
    explainer: Literal["gemini", "groq"] | None = None

    @model_validator(mode="after")
    def validate_dates(self) -> "Request":
        if (self.start is None) != (self.end is None):
            raise ValueError("Provide both date bounds")
        if (
            self.start
            and self.end
            and (self.end < self.start or self.end - self.start > timedelta(days=2200))
        ):
            raise ValueError("Invalid research date range")
        return self


class Prediction(Contract):
    fixture: str
    competition: str
    season: str
    created_at: AwareDatetime
    cutoff: AwareDatetime
    kickoff: AwareDatetime | None
    source_date: date
    snapshot: Feature
    model: str = "poisson-prospective-v1"
    training_window: tuple[date, date] | None = None
    probability: tuple[float, float, float] | None = None
    goal_distribution: list[list[float]] | None = None
    abstention: str | None = None
    uncertainty: float | None = None


def audit_prediction(item: Prediction) -> list[str]:
    flags = []
    feature = item.snapshot
    if item.fixture != feature.fixture or item.competition != feature.competition:
        flags.append("identity_mismatch")
    if feature.mode != "prospective" or feature.available_at > item.cutoff:
        flags.append("information_leakage")
    if item.cutoff != feature.cutoff or item.cutoff > item.created_at:
        flags.append("invalid_cutoff")
    if item.model != "poisson-prospective-v1":
        flags.append("unknown_model")
    deadline = item.kickoff or datetime.combine(item.source_date, datetime.min.time(), tzinfo=UTC)
    if item.created_at >= deadline:
        flags.append("late_prediction")
    if bool(item.abstention) == bool(item.probability):
        flags.append("invalid_abstention")
    if item.abstention and item.goal_distribution:
        flags.append("scores_with_abstention")
    if item.probability:
        if item.training_window is None or min(feature.home_games, feature.away_games) < 2:
            flags.append("missing_model_evidence")
        if not item.kickoff:
            flags.append("kickoff_unverified")
        if any(not isfinite(v) or not 0 <= v <= 1 for v in item.probability) or (
            abs(sum(item.probability) - 1) > 1e-9
        ):
            flags.append("invalid_probability")
        score_grid = item.goal_distribution
        if (
            not score_grid
            or len(score_grid) != 13
            or any(
                len(row) != 13 or any(not isfinite(v) or v < 0 for v in row) for row in score_grid
            )
            or abs(sum(map(sum, score_grid)) - 1) > 1e-9
            or any(
                abs(a - b) > 1e-9
                for a, b in zip(outcome(score_grid), item.probability, strict=True)
            )
        ):
            flags.append("invalid_goal_distribution")
    return flags


class ResearchReport(Contract):
    title: str
    mode: str
    version: str = MODEL_VERSION
    dataset_sha256: str | None = None
    competitions: list[str] = Field(default_factory=list)
    lines: list[str] = Field(default_factory=list)
    coverage: dict[str, int] = Field(default_factory=dict)
    results: list[Evaluation] = Field(default_factory=list)
    elapsed_ms: int | None = None


class Research:
    def __init__(self, repository: FootballRepository, competitions: tuple[str, ...]) -> None:
        self.repository, self.competitions = repository, competitions
        self.store = ResearchStore(repository.sessions)
        self.router: ModelRouter | None = None
        self.current_season: str | None = None

    def rows(self, request: Request, as_of: datetime | None = None) -> dict[str, list[Fixture]]:
        keys = (request.competition,) if request.competition else self.competitions
        if any(key not in self.competitions for key in keys):
            raise ValueError("Competition not provisioned")
        conditions: list[ColumnElement[bool]] = [ObservationRow.competition.in_(keys)]
        if as_of:
            conditions.append(ObservationRow.observed_at <= as_of)
        grouped: dict[str, list[Fixture]] = {key: [] for key in keys}
        with self.repository.sessions() as db:
            query = self.repository.current(*conditions).order_by(ObservationRow.identity)
            for row in db.scalars(query):
                item = Fixture.model_validate(row.payload)
                if not request.start or (
                    request.end and request.start <= item.source_date <= request.end
                ):
                    grouped[row.competition].append(item)
        return grouped

    def hash_rows(self, rows: dict[str, list[Fixture]]) -> str:
        digest = sha256(MODEL_VERSION.encode())
        for key, fixtures in sorted(rows.items()):
            digest.update(key.encode())
            for fixture in fixtures:
                digest.update(fixture.model_dump_json().encode())
        return digest.hexdigest()

    async def features(self, context: AgentContext, request: Request) -> ResearchReport:
        context.require("football:research")
        rows = self.rows(request)
        digest = sha256()
        coverage = {}
        versions = self.hash_rows(rows)
        for key, group in rows.items():
            features = replay(group)
            coverage[key] = len(features)
            for row in features:
                digest.update(row.feature.digest().encode())
        report = ResearchReport(
            title="Sürümlü futbol özellikleri",
            mode="arşiv simülasyonu",
            dataset_sha256=versions,
            competitions=list(rows),
            coverage=coverage,
            lines=[f"Özellik özeti SHA-256 {digest.hexdigest()}"],
        )
        with self.repository.sessions.begin() as db:
            self.store.put(
                db,
                f"features:{versions}",
                "feature_manifest",
                report.model_dump(mode="json"),
                datetime.now(UTC),
            )
        return report

    async def backtest(self, context: AgentContext, request: Request) -> ResearchReport:
        context.require("football:research")
        then = monotonic()
        with self.repository.sessions() as gate:
            if not gate.scalar(text("SELECT pg_try_advisory_lock(913790431)")):
                raise ValueError("Research already running")
            try:
                available = self.rows(request)
                rows = {
                    key: [
                        row
                        for row in fixtures
                        if row.source.provider == "openfootball"
                        and row.corroboration is None
                        and (request.start is not None or row.season != self.current_season)
                    ]
                    for key, fixtures in available.items()
                }
                digest = self.hash_rows(rows)
                results = [evaluate(key, fixtures) for key, fixtures in rows.items()]
                lines = ["Kronolojik arşiv simülasyonu. Tarihsel gözlemler geçmişe atfedilmedi."]
                for item in results:
                    if item.reason:
                        lines.append(f"{item.competition}: yetersiz kronolojik örnek.")
                    else:
                        equal = item.models["equal"]
                        lines.append(
                            f"{item.competition}: test {item.test}, eşit topluluk "
                            f"log kaybı {equal.log_loss:.3f}, doğruluk %{equal.accuracy * 100:.1f}."
                        )
                report = ResearchReport(
                    title="Futbol istatistiksel araştırma",
                    mode="arşiv simülasyonu",
                    dataset_sha256=digest,
                    competitions=list(rows),
                    lines=lines,
                    coverage={key: len(value) for key, value in rows.items()},
                    results=results,
                    elapsed_ms=round((monotonic() - then) * 1000),
                )
                with self.repository.sessions.begin() as db:
                    self.store.put(
                        db,
                        f"evaluation:{digest}",
                        "evaluation",
                        report.model_dump(mode="json"),
                        datetime.now(UTC),
                    )
                return report
            finally:
                gate.execute(text("SELECT pg_advisory_unlock(913790431)"))

    async def forecast(self, context: AgentContext, request: Request) -> ResearchReport:
        context.require("football:prediction")
        cutoff = datetime.now(UTC)
        rows = self.rows(request, cutoff)
        coverage: dict[str, int] = {}
        lines = []
        with self.repository.sessions.begin() as db:
            db.execute(text("SELECT pg_advisory_xact_lock(913790422)"))
            for key, fixtures in rows.items():
                created = 0
                state = FeatureState()
                past = [
                    row
                    for row in fixtures
                    if row.source_date < cutoff.date()
                    and row.source.retrieved_at <= cutoff
                    and row.result is not None
                ]
                for row in sorted(past, key=lambda x: (x.source_date, identity(x))):
                    state.update(row)
                upcoming = sorted(
                    [
                        row
                        for row in fixtures
                        if cutoff.date() < row.source_date <= cutoff.date() + timedelta(days=10)
                        and row.result is None
                        and row.status in {"listed", "scheduled"}
                    ],
                    key=lambda x: (x.source_date, identity(x)),
                )[:2]
                for candidate in upcoming:
                    identifier = identity(candidate)
                    latest = db.scalar(
                        select(ObservationRow)
                        .where(ObservationRow.identity == identifier)
                        .order_by(ObservationRow.revision.desc())
                        .limit(1)
                    )
                    if not latest or latest.observed_at > cutoff:
                        continue
                    item = Fixture.model_validate(latest.payload)
                    if item.result or item.status not in {"listed", "scheduled"}:
                        continue
                    snapshot = state.feature(item, cutoff, "prospective")
                    now = datetime.now(UTC)
                    scores = None
                    p = None
                    abstention = None
                    if item.kickoff is None:
                        abstention = "unverified_utc_kickoff"
                    elif min(snapshot.home_games, snapshot.away_games) < 2:
                        abstention = "insufficient_team_observations"
                    elif key.startswith("uefa_"):
                        abstention = "unreviewed_cup_target"
                    else:
                        scores = grid(*rates(snapshot))
                        p = outcome(scores)
                        if max(p) < 0.42:
                            abstention, p, scores = "high_uncertainty", None, None
                    prediction = Prediction(
                        fixture=identifier,
                        competition=key,
                        season=item.season,
                        created_at=now,
                        cutoff=cutoff,
                        kickoff=item.kickoff,
                        source_date=item.source_date,
                        snapshot=snapshot,
                        probability=p,
                        goal_distribution=scores,
                        abstention=abstention,
                        training_window=(
                            min(r.source_date for r in past),
                            max(r.source_date for r in past),
                        )
                        if past
                        else None,
                        uncertainty=1 - max(p) if p else None,
                    )
                    if audit_prediction(prediction):
                        continue
                    stable = (
                        f"prediction:{identifier}:{prediction.model}:"
                        f"{cutoff.date()}:{latest.revision}"
                    )
                    if db.get(ResearchRow, stable) is not None:
                        continue
                    self.store.put(
                        db,
                        f"feature:{snapshot.digest()}",
                        "feature",
                        snapshot.model_dump(mode="json"),
                        now,
                    )
                    self.store.put(
                        db, stable, "prediction", prediction.model_dump(mode="json"), now
                    )
                    created += 1
                    lines.append(
                        f"{key} · {item.source_date} · {abstention or 'araştırma olasılığı'}"
                    )
                coverage[key] = created
        return ResearchReport(
            title="İleriye dönük futbol araştırması",
            mode="gözlem anı",
            competitions=list(rows),
            coverage=coverage,
            lines=lines,
        )

    async def audit(self, context: AgentContext, request: Request) -> ResearchReport:
        context.require("football:research")
        payloads = self.store.latest("prediction", 100)
        items = [Prediction.model_validate(row) for row in payloads]
        flags = [flag for item in items for flag in audit_prediction(item)]
        with self.repository.sessions() as db:
            for item in items:
                if not item.snapshot.references:
                    continue
                rows = db.scalars(
                    self.repository.current(
                        ObservationRow.identity.in_(item.snapshot.references),
                        ObservationRow.observed_at <= item.cutoff,
                    )
                ).all()
                if {row.identity for row in rows} != set(item.snapshot.references) or any(
                    (fixture := Fixture.model_validate(row.payload)).source_date
                    >= item.cutoff.date()
                    or fixture.result is None
                    for row in rows
                ):
                    flags.append("persisted_provenance_mismatch")
        if items:
            original = items[0]
            future = original.snapshot.model_copy(
                update={"available_at": original.cutoff + timedelta(days=1)}
            )
            if "information_leakage" in audit_prediction(
                original.model_copy(update={"snapshot": future})
            ):
                flags.append("sentetik ileri tarihli özellik reddedildi")
        report = ResearchReport(
            title="Tahmin denetimi",
            mode="gözlem anı",
            lines=[f"İncelenen kayıt: {len(items)}", *flags],
        )
        with self.repository.sessions.begin() as db:
            self.store.put(
                db,
                f"audit:{context.run_id}",
                "audit",
                report.model_dump(mode="json"),
                datetime.now(UTC),
            )
        return report

    async def ensemble(self, context: AgentContext, request: Request) -> ResearchReport:
        context.require("football:research")
        latest = self.store.latest("evaluation")
        report = (
            ResearchReport.model_validate(latest[0])
            if latest
            else ResearchReport(
                title="Topluluk modeli",
                mode="arşiv simülasyonu",
                lines=["Henüz doğrulanmış değerlendirme yok."],
            )
        )
        lines = []
        for row in report.results:
            if request.competition and row.competition != request.competition:
                continue
            if not row.models:
                lines.append(f"{row.competition}: karşılaştırma için veri yetersiz.")
                continue
            individual = min(row.models[key].log_loss for key in row.weights)
            equal = row.models["equal"].log_loss
            weighted = row.models["validation"].log_loss
            lines.append(
                f"{row.competition}: n={row.test}, en düşük tek model kaybı {individual:.3f}, "
                f"eşit {equal:.3f}, doğrulama ağırlıklı {weighted:.3f}."
            )
        return report.model_copy(
            update={"title": "Topluluk modeli", "lines": lines or report.lines}
        )

    async def analysis(self, context: AgentContext, request: Request) -> ResearchReport:
        context.require("football:research")
        latest = self.store.latest("evaluation")
        report = (
            ResearchReport.model_validate(latest[0])
            if latest
            else ResearchReport(
                title="Futbol araştırması",
                mode="arşiv simülasyonu",
                lines=["Henüz değerlendirme yok."],
            )
        )
        lines = list(report.lines)
        if request.explainer:
            context.require("football:public-analysis")
            router = self.router
            if router is None:
                lines.append("İzinli kamusal açıklama rotası etkin değil.")
            else:
                items = self.rows(Request(competition=request.competition or "eng_pl"))
                public = next(
                    (
                        item
                        for fixtures in items.values()
                        for item in fixtures
                        if item.source.provider == "openfootball"
                        and item.corroboration is None
                        and item.result
                        and item.source.url.startswith(
                            "https://raw.githubusercontent.com/openfootball/"
                        )
                    ),
                    None,
                )
                if public and public.result:
                    choice = next(
                        (
                            m
                            for m in router.catalog.for_agent("football_analysis")
                            if m.provider == request.explainer
                        ),
                        None,
                    )
                    if choice:
                        body = ProviderRequest(
                            model=choice.model,
                            model_version=choice.revision,
                            explicit_model=choice.id,
                            correlation_id=uuid4(),
                            data_class=DataClass.PUBLIC,
                            public_sharing_approved=True,
                            prompt_version="public-football-explanation-v1",
                            schema_={
                                "type": "object",
                                "properties": {
                                    "theme": {
                                        "type": "string",
                                        "enum": ["single_result", "coverage"],
                                    }
                                },
                                "required": ["theme"],
                                "additionalProperties": False,
                            },
                            messages=(
                                ChatMessage(
                                    role="user",
                                    content=(
                                        "Choose one explanation theme for this public "
                                        "CC0 football record. "
                                        "Use single_result for limited evidence, "
                                        "or coverage if source coverage is the central limitation. "
                                        f"{public.source.url} · score "
                                        f"{public.result.home}-{public.result.away}"
                                    ),
                                ),
                            ),
                        )
                        try:
                            response = await router.interpret(
                                context.run_id,
                                body,
                                lambda value: value,
                                agent="football_analysis",
                                single_attempt=True,
                            )
                        except ProviderError as error:
                            lines.append(f"{request.explainer} kamusal açıklama: {error.code}.")
                        else:
                            themes = {
                                "single_result": (
                                    "Tek maç sonucu olasılık hesaplamak için yeterli değil."
                                ),
                                "coverage": (
                                    "Kaynak kapsamı organizasyonlar ve sezonlar arasında değişiyor."
                                ),
                            }
                            safe = themes.get(str(response.get("theme")))
                            if safe:
                                lines.append(
                                    f"{request.explainer}: {safe} Kaynak: {public.source.url}"
                                )
        return report.model_copy(update={"results": [], "lines": lines})

    def register(self, schemas: SchemaRegistry) -> dict[tuple[str, str], Agent]:
        schemas.register("football.research.input@1", Request)
        schemas.register("football.research.report@1", ResearchReport)
        return {
            (name, "1.0.0"): typed_agent(Request, fn)
            for name, fn in (
                ("football_feature_engineering", self.features),
                ("football_statistical_modeling", self.backtest),
                ("football_prediction", self.forecast),
                ("football_ensemble", self.ensemble),
                ("football_analysis", self.analysis),
                ("football_prediction_audit", self.audit),
                ("football_backtesting", self.backtest),
            )
        }
