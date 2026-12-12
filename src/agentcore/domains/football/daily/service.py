"""Local daily research lifecycle and append-only research memory."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, Literal
from uuid import UUID
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, Field, JsonValue
from sqlalchemy import DateTime, cast, select, text
from sqlalchemy.orm import Session

from agentcore.contracts import AgentContext, Contract, Payload, WorkflowRun
from agentcore.domains.football.contracts import Fixture, FootballInput
from agentcore.domains.football.daily.adaptive_shadow import (
    AdaptiveShadow,
    candidate_at,
    make_shadow,
)
from agentcore.domains.football.daily.conclusions import (
    POLICY,
    Conclusion,
    SelectionPolicy,
    Validation,
    select_conclusion,
)
from agentcore.domains.football.daily.count_lifecycle import (
    Candidate,
    CountForecast,
    available,
    forecasts,
)
from agentcore.domains.football.daily.evidence import (
    FACTOR_GROUPS,
    FACTOR_VERSION,
    Finding,
    synthesize,
)
from agentcore.domains.football.daily.math import (
    BLOCKED,
    CATEGORIES,
    GOAL_THRESHOLDS,
    MODEL,
    categories,
    goal_threshold,
    score,
    simulate,
    targets,
    valid,
)
from agentcore.domains.football.daily.presentation import digest, message_pages, render
from agentcore.domains.football.daily.reasoning import investigate_run
from agentcore.domains.football.daily.scenarios import (
    ScenarioReview,
    build_reviews,
    observed_before,
)
from agentcore.domains.football.daily.specialists import (
    Contribution,
    contextual_findings,
    contribution_record,
    squad_snapshots,
    statpal_lineup_context,
)
from agentcore.domains.football.pitch_bulk import (
    corroborated_kickoffs,
    match_evidence_many,
    pitch_bulk,
)
from agentcore.domains.football.pitch_bulk import coverage as pitch_coverage
from agentcore.domains.football.providers import ProviderFault
from agentcore.domains.football.repositories import ObservationRow, identity
from agentcore.domains.football.research.accountability import (
    FixtureReview,
    assess,
    compare_fixture,
)
from agentcore.domains.football.research.adaptive_study import current_adaptive
from agentcore.domains.football.research.calendar_pressure import Pressure
from agentcore.domains.football.research.challenger import ResearchModels, freshest
from agentcore.domains.football.research.context_runtime import Applied, Prepared, apply_comparison
from agentcore.domains.football.research.events import FixtureComparison, Registry
from agentcore.domains.football.research.factor_engine import ADAPTIVE_FEATURE_VERSION, live_vectors
from agentcore.domains.football.research.factor_performance import score_research
from agentcore.domains.football.research.features import Feature, FeatureState, label
from agentcore.domains.football.research.models import grid, rates
from agentcore.domains.football.research.service import Request, Research
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.persistence.models import AttemptRow, RunRow
from agentcore.platform.models import OccurrenceRow
from agentcore.platform.scheduler import MissingOutput

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService
    from agentcore.platform.scheduler import Scheduler

ISTANBUL = ZoneInfo("Europe/Istanbul")


class DailyInput(Contract):
    day: date | None = None
    reevaluate_day: date | None = None
    period: Literal["day", "week", "month", "cumulative"] = "day"
    research_only: bool = False
    adaptive_only: bool = False
    recover_missing: bool = False


class DailyMatch(Contract):
    fixture: str
    opposition: tuple[str, str]
    competition: str
    kickoff: AwareDatetime | None
    source: str
    observed_at: AwareDatetime
    snapshot: Feature
    factors: list[Finding]
    synthesis: list[str]
    probabilities: dict[str, list[float]]
    abstention: str | None
    model: str = MODEL
    contributions: list[Contribution] = Field(default_factory=list)
    scenario: ScenarioReview | None = None
    count_forecasts: list[CountForecast] = Field(default_factory=list)
    factor_review: FixtureReview | None = None
    conclusion: Conclusion | None = None
    adaptive_shadow: AdaptiveShadow | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    comparison: FixtureComparison | None = Field(default=None, exclude_if=lambda item: item is None)
    calendar_pressure: Pressure | None = Field(default=None, exclude_if=lambda item: item is None)
    context_models: dict[str, Applied] = Field(
        default_factory=dict, exclude_if=lambda item: not item
    )


class DailyRun(Contract):
    day: date
    start: AwareDatetime
    end: AwareDatetime
    created_at: AwareDatetime
    rows: list[DailyMatch]
    counts: dict[str, int]
    factor_version: str = FACTOR_VERSION
    mode: Literal["daily", "prospective_test"] = "daily"
    record_key: str | None = None
    revision_of: str | None = Field(default=None, exclude_if=lambda value: value is None)
    limitations: list[str] = Field(default_factory=list)
    audit: dict[str, list[str]] = Field(default_factory=dict)
    evidence_version: Literal[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] = 1
    preparation_required: bool = False
    event_registry: Registry | None = Field(default=None, exclude_if=lambda item: item is None)


class DailyReport(Contract):
    title: str
    status: str = "verified"
    lines: list[str]
    coverage: dict[str, int] = Field(default_factory=dict)
    owner_messages: list[str] = Field(default_factory=list)
    forecast_record: str | None = Field(default=None, exclude_if=lambda value: value is None)
    detail_messages: list[str] = Field(default_factory=list)
    promotion_ready: list[str] = Field(default_factory=list)


def window(day: date) -> tuple[datetime, datetime]:
    return tuple_to_utc(day), tuple_to_utc(day + timedelta(days=1))


def tuple_to_utc(day: date) -> datetime:
    return datetime.combine(day, time(8), ISTANBUL).astimezone(UTC)


def observed(item: Fixture) -> datetime:
    return max(
        item.source.retrieved_at,
        item.corroboration.retrieved_at if item.corroboration else item.source.retrieved_at,
    )


def pregame_state(fixtures: list[Fixture], cutoff: datetime) -> FeatureState:
    state = FeatureState(track_opponents=True)
    for item in sorted(
        fixtures,
        key=lambda row: (
            row.kickoff or datetime.combine(row.source_date, time.min, UTC),
            identity(row),
        ),
    ):
        if observed(item) <= cutoff and (
            item.kickoff < cutoff if item.kickoff is not None else item.source_date < cutoff.date()
        ):
            state.update(item)
    return state


def legacy_audit(db: Session, key: str, run: DailyRun, audits: list[ResearchRow]) -> set[str]:
    if not key.startswith("daily-preview:") or run.evidence_version != 1:
        return set()
    try:
        run_id = UUID(key.removeprefix("daily-preview:"))
    except ValueError:
        return set()
    workflow = db.get(RunRow, run_id)
    if (
        workflow is None
        or workflow.workflow_id != "football_prospective_test"
        or workflow.status != "succeeded"
    ):
        return set()
    steps = db.scalars(
        select(AttemptRow).where(
            AttemptRow.run_id == workflow.id,
            AttemptRow.agent_id == "football_daily_verification",
            AttemptRow.status == "succeeded",
        )
    ).all()
    if len(steps) != 1 or steps[0].finished_at is None:
        return set()
    step = steps[0]
    finished_at = step.finished_at
    assert finished_at is not None
    found = [
        row
        for row in audits
        if row.data.get("record_key") is None
        and row.data.get("day") == run.day.isoformat()
        and row.data.get("mode") == run.mode
        and step.started_at <= row.created_at <= finished_at
    ]
    if len(found) != 1 or not isinstance(flags := found[0].data.get("flags"), dict):
        return set()
    lines = (workflow.output or {}).get("lines")
    if (
        not isinstance(lines, list)
        or f"Denetlenen {len(run.rows)} · karantina {len(flags)}" not in lines
    ):
        return set()
    return {row.fixture for row in run.rows} - flags.keys() - run.audit.keys()


def audited_matches(
    db: Session, as_of: datetime, fixture_id: str | None = None
) -> Iterator[tuple[DailyRun, DailyMatch]]:
    """Read only positively audited, immutable pre-match snapshots in creation order."""
    passed: dict[str, set[str]] = defaultdict(set)
    rejected: dict[str, set[str]] = defaultdict(set)
    audits = list(
        db.scalars(
            select(ResearchRow).where(
                ResearchRow.kind == "daily_audit", ResearchRow.created_at <= as_of
            )
        )
    )
    for record in audits:
        marker, matches, flags = (record.data.get(key) for key in ("record_key", "passed", "flags"))
        if not isinstance(marker, str):
            continue
        if isinstance(matches, list):
            passed[marker].update(fixture for fixture in matches if isinstance(fixture, str))
        if isinstance(flags, dict):
            rejected[marker].update(flags)
    records = select(ResearchRow).where(
        ResearchRow.kind.in_(("daily_football", "daily_prospective_test")),
        ResearchRow.created_at <= as_of,
    )
    if fixture_id is not None:
        records = records.where(ResearchRow.data["rows"].contains([{"fixture": fixture_id}]))
    for record in db.scalars(records.order_by(ResearchRow.created_at, ResearchRow.key)):
        run = DailyRun.model_validate(record.data)
        if run.record_key is None:
            run = run.model_copy(update={"record_key": record.key})
        eligible = passed.get(record.key, set()) - rejected.get(record.key, set())
        if record.key not in passed and record.key not in rejected:
            eligible = legacy_audit(db, record.key, run, audits)
        for match in run.rows:
            if fixture_id is not None and match.fixture != fixture_id:
                continue
            if match.fixture in eligible and (
                not match.probabilities
                or (
                    match.kickoff
                    and run.start <= run.created_at < match.kickoff < run.end
                    and match.snapshot.mode == "prospective"
                    and match.snapshot.cutoff == run.start
                    and match.snapshot.available_at <= run.start
                    and match.observed_at <= run.start
                    and set(match.probabilities) == set(CATEGORIES)
                    and all(valid(p) for p in match.probabilities.values())
                )
            ):
                yield run, match


def audit(item: DailyMatch, cutoff: datetime, end: datetime, created: datetime) -> list[str]:
    flags = []
    f = item.snapshot
    if (
        item.observed_at > cutoff
        or f.available_at > cutoff
        or f.cutoff != cutoff
        or f.mode != "prospective"
        or created < cutoff
    ):
        flags.append("future_or_unverified_evidence")
    if f.fixture != item.fixture or f.competition != item.competition or item.model != MODEL:
        flags.append("identity_or_model")
    if item.kickoff and not cutoff <= item.kickoff < end:
        flags.append("outside_window")
    if bool(item.abstention) == bool(item.probabilities):
        flags.append("abstention_contract")
    if item.probabilities:
        expected = categories(grid(*rates(f)))
        if not item.kickoff or item.kickoff <= created:
            flags.append("late_or_unverified_kickoff")
        if set(expected) != set(item.probabilities) or any(
            not valid(p)
            or len(p) != len(expected[k])
            or any(abs(a - b) > 1e-9 for a, b in zip(p, expected[k], strict=True))
            for k, p in item.probabilities.items()
            if k in expected
        ):
            flags.append("invalid_distribution")
    _, factor_flags = synthesize(item.factors, cutoff)
    flags.extend(reason for reason in factor_flags if reason.startswith("unsupported"))
    return flags


class DailyResearch:
    def __init__(self, football: "FootballService", research: Research) -> None:
        self.football = football
        self.research = research
        self.store = ResearchStore(research.repository.sessions)

    def owner_report(
        self, scheduler: "Scheduler", owner: UUID, now: datetime
    ) -> tuple[WorkflowRun, DailyRun] | None:
        today = now.astimezone(ISTANBUL).date().isoformat()
        revision_input: Payload = {"reevaluate_day": today}
        for workflow, inputs in (
            ("football_prospective_test", revision_input),
            ("football_daily_research", None),
            ("football_prospective_test", None),
        ):
            found = scheduler.latest_report(workflow, owner, input_contains=inputs)
            run = self.saved_report(found, now) if found else None
            if found and run and (inputs is None or any(row.probabilities for row in run.rows)):
                return found, run
        return None

    def saved_report(self, workflow: WorkflowRun, now: datetime) -> DailyRun | None:
        """Recover today's audited presentation for reports created before this renderer."""
        with self.research.repository.sessions() as db:
            preview = workflow.workflow_id == "football_prospective_test"
            day = now.astimezone(ISTANBUL).date()
            key = f"daily-preview:{workflow.id}" if preview else f"daily-v2:{day}"
            row = db.get(ResearchRow, key)
            if row is None:
                return None
            run = DailyRun.model_validate(row.data)
            if run.day != day:
                return None
            audits = db.scalars(
                select(ResearchRow)
                .where(
                    ResearchRow.kind == "daily_audit",
                    ResearchRow.created_at >= row.created_at,
                    ResearchRow.created_at <= workflow.updated_at,
                    ResearchRow.data["mode"].astext == run.mode,
                    ResearchRow.data["day"].astext == day.isoformat(),
                )
                .limit(2)
            ).all()
            if len(audits) != 1:
                return None
            proof = audits[0].data
            if proof.get("record_key") not in (None, key):
                return None
            if proof.get("record_key") is None and (
                not preview or row.created_at < workflow.created_at
            ):
                return None
            flags = proof.get("flags")
            if not isinstance(flags, dict):
                return None
            failures = {fixture for fixture in flags} | set(run.audit)
            return run.model_copy(
                update={
                    "rows": [match for match in run.rows if match.fixture not in failures],
                    "audit": {fixture: [] for fixture in failures},
                }
            )

    def present_saved(self, run: DailyRun) -> list[str]:
        return message_pages(digest(run).splitlines())

    def findings(self, feature: Feature, evidence: Mapping[str, Payload]) -> list[Finding]:
        facts: dict[str, list[JsonValue]] = {
            "recent_form": [feature.home_points, feature.away_points],
            "home_away": [feature.home_games, feature.away_games],
            "opponent_strength": [feature.home_elo, feature.away_elo],
            "scoring": [feature.home_attack, feature.away_attack],
        }
        result = [
            Finding(
                factor=factor,
                specialist=group,
                source=feature.digest(),
                observed_at=feature.available_at,
                status="verified",
                value=stat_values,
            )
            if (stat_values := facts.get(factor))
            and all(v is not None for v in stat_values)
            and min(feature.home_games, feature.away_games) >= 2
            else Finding(factor=factor, specialist=group)
            for group, factors in FACTOR_GROUPS.items()
            for factor in factors
        ]
        for field, factors in (
            ("lineups", ("starting_lineups", "formation")),
            ("detail", ("referee", "venue")),
        ):
            record = evidence.get(field, {})
            data, timestamp = record.get("data"), record.get("available_at")
            if (
                record.get("phase") == "post_match"
                or record.get("status") != "observed"
                or not isinstance(data, dict)
                or not isinstance(timestamp, str)
            ):
                continue
            for factor in factors:
                if field == "detail":
                    value = data.get("stadium" if factor == "venue" else "referee")
                else:
                    confirmed = data.get("confirmed")
                    sides = (
                        (confirmed.get("home"), confirmed.get("away"))
                        if isinstance(confirmed, dict)
                        else (None, None)
                    )
                    value = None
                    if all(isinstance(side, dict) for side in sides):
                        value = [
                            side.get("formation" if factor == "formation" else "starters")
                            for side in sides
                            if isinstance(side, dict)
                        ]
                        if (
                            not all(isinstance(item, str) and item for item in value)
                            if factor == "formation"
                            else not all(
                                isinstance(item, list) and len(item) == 11 for item in value
                            )
                        ):
                            value = None
                    if value and factor == "starting_lineups":
                        # Persist confirmed counts only. Names stay in the private source store.
                        value = list[JsonValue]((11, 11))
                if value:
                    result = [item for item in result if item.factor != factor]
                    result.append(
                        Finding(
                            factor=factor,
                            specialist="tactical" if field == "lineups" else "environment",
                            status="verified",
                            source=f"pitchapi:{record['match']}:{field}",
                            observed_at=datetime.fromisoformat(timestamp),
                            value=value,
                        )
                    )
        return result

    def missing_output(self, db: Session, now: datetime) -> MissingOutput | None:
        day = now.astimezone(ISTANBUL).date()
        start, end = window(day)
        if start - timedelta(minutes=7) <= now < start:
            preparation = db.scalar(
                select(ResearchRow.key)
                .where(
                    ResearchRow.kind == "daily_preparation",
                    ResearchRow.data["day"].astext == day.isoformat(),
                    ResearchRow.created_at <= now,
                )
                .limit(1)
            )
            if preparation is None:
                return MissingOutput(
                    "football_daily_refresh",
                    start - timedelta(minutes=15),
                    {"day": day.isoformat()},
                )
        if now < start + timedelta(minutes=5):
            return None
        key = f"daily-v2:{day}"
        row = db.get(ResearchRow, key)
        if row is not None and db.scalar(
            select(ResearchRow.key)
            .where(
                ResearchRow.kind == "daily_audit",
                ResearchRow.data["record_key"].astext == key,
            )
            .limit(1)
        ):
            return None
        eligible = self.football.repository.current(
            ObservationRow.competition.in_(self.football.enabled),
            ObservationRow.season == self.football.current,
            ObservationRow.observed_at <= now,
        )
        kickoff_at = cast(ObservationRow.payload["kickoff"].astext, DateTime(timezone=True))
        if (
            db.scalar(
                eligible.where(
                    kickoff_at > now,
                    kickoff_at < end,
                    ObservationRow.payload["status"].astext.in_(("scheduled", "listed", "unknown")),
                ).limit(1)
            )
            is None
        ):
            return None
        return MissingOutput(
            "football_daily_research", start, {"day": day.isoformat(), "recover_missing": True}
        )

    async def prepare(self, context: AgentContext, request: DailyInput) -> DailyReport:
        context.require("football:prepare")
        at = datetime.now(UTC)
        plan = self._scheduled_request(context, request)
        day = plan.day or at.astimezone(ISTANBUL).date()
        start, _ = window(day)
        if at >= start:
            return DailyReport(
                title="Futbol hazırlığı",
                status="late",
                lines=["Hazırlık 08.00 kesiminden sonra başlatıldı."],
            )
        if saved := self.preparation(day, start):
            saved_lines = saved["lines"]
            assert isinstance(saved_lines, list)
            return DailyReport(
                title="Futbol hazırlığı",
                status=str(saved["status"]),
                lines=[str(item) for item in saved_lines],
            )
        fixture = await self.football.sync(context, FootballInput())
        try:
            match = await pitch_bulk(self.football, maximum=22, incremental=True)
        except ProviderFault as error:
            match = {"status": str(error)}
        counts = pitch_coverage(self.football)
        quality = await self.football.quality(context, FootballInput())
        stamp = datetime.now(UTC)
        missing = [key for key, value in fixture.coverage.items() if not value]
        status = (
            "verified"
            if stamp <= start and not missing and match["status"] == "ready"
            else "partial"
        )
        lines = [
            f"Fikstür alımı {fixture.observed} · kaynak boşluğu {', '.join(missing) or 'yok'}",
            f"PitchAPI maç/oyuncu alımı {match['status']} · "
            f"aşama isteği {match.get('requests', 0)}",
            f"Yerel bağlam ve kalite kontrolü · {len(quality.issues)} bulgu · "
            f"{counts['detail_records']} PitchAPI ayrıntısı",
        ]
        payload: Payload = {
            "day": day.isoformat(),
            "status": status,
            "fresh": [key for key, value in fixture.coverage.items() if value],
            "lines": list[JsonValue](lines),
            "quality": quality.model_dump(mode="json"),
        }
        with self.research.repository.sessions.begin() as db:
            self.store.put(
                db, f"daily-prep:{day}:{stamp.isoformat()}", "daily_preparation", payload, stamp
            )
        return DailyReport(title="Futbol hazırlığı", status=status, lines=lines)

    def preparation(self, day: date, cutoff: datetime) -> Payload | None:
        with self.research.repository.sessions() as db:
            row = db.scalar(
                select(ResearchRow)
                .where(
                    ResearchRow.kind == "daily_preparation",
                    ResearchRow.data["day"].astext == day.isoformat(),
                    ResearchRow.created_at <= cutoff,
                )
                .order_by(ResearchRow.created_at.desc())
                .limit(1)
            )
            return row.data if row else None

    async def daily(self, context: AgentContext, request: DailyInput) -> DailyReport:
        context.require("football:daily")

        def clock() -> datetime:
            return datetime.now(UTC)

        now = clock()
        if context.workflow_id == "football_prospective_test":
            return self.run(
                request,
                now,
                preview_key=f"daily-preview:{context.run_id}",
                clock=clock,
                context_run=context.run_id,
            )
        return self.run(
            self._scheduled_request(context, request),
            now,
            require_preparation=True,
            clock=clock,
            context_run=context.run_id,
        )

    def _scheduled_request(self, context: AgentContext, request: DailyInput) -> DailyInput:
        with self.research.repository.sessions() as db:
            scheduled = db.scalar(
                select(OccurrenceRow.scheduled_at).where(OccurrenceRow.run_id == context.run_id)
            )
        if scheduled and request.day is None:
            return request.model_copy(update={"day": scheduled.astimezone(ISTANBUL).date()})
        return request

    @staticmethod
    def conclude(
        match: DailyMatch,
        validation: Validation,
        registry: Registry,
        research: ResearchModels | None,
        candidates: dict[str, list[tuple[str, Candidate, bool]]],
    ) -> DailyMatch:
        if match.probabilities and match.factor_review:
            versions = [
                active
                for _, model, active in candidates.get("all", ())
                if research
                and model.category == "joint_goals"
                and model.dataset == research.dataset
            ]
            comparison = compare_fixture(
                match.snapshot,
                match.factor_review,
                registry,
                research,
                shadow=bool(versions),
                approved=any(versions),
            )
            match = match.model_copy(update={"comparison": comparison})
        return match.model_copy(update={"conclusion": select_conclusion(match, validation, POLICY)})

    @staticmethod
    def research_model(
        db: Session,
        cutoff: datetime,
        candidates: dict[str, list[tuple[str, Candidate, bool]]],
        *,
        primary: bool = False,
    ) -> ResearchModels | None:
        if primary:
            return current_adaptive(db, cutoff) or freshest(db, cutoff)
        goals = [
            (active, model.dataset)
            for _, model, active in candidates.get("all", ())
            if model.category == "joint_goals"
        ]
        return freshest(db, cutoff, [dataset for _, dataset in sorted(goals, reverse=True)])

    def run(
        self,
        request: DailyInput,
        now: datetime,
        *,
        preview_key: str | None = None,
        require_preparation: bool = False,
        clock: Callable[[], datetime] | None = None,
        context_run: UUID | None = None,
        context_shadow_only: bool = False,
    ) -> DailyReport:
        if context_shadow_only and not preview_key:
            raise ValueError("A shadow-only snapshot requires a separate prospective key")
        if request.reevaluate_day and not preview_key:
            raise ValueError("Use a pre-match workflow to reevaluate an existing cohort")
        day = request.reevaluate_day or request.day or now.astimezone(ISTANBUL).date()
        start, end = (now, now + timedelta(days=1)) if preview_key else window(day)
        if now < start:
            raise ValueError("Daily cutoff has not opened")
        if request.recover_missing:
            if preview_key or not start <= now < end or day != now.astimezone(ISTANBUL).date():
                raise ValueError("Missing-output recovery requires the current pre-match window")
            start = now
        key = preview_key or f"daily-v2:{day}"
        prep = self.preparation(day, start) if require_preparation else None
        fresh_value = prep.get("fresh") if prep else None
        fresh = {str(key) for key in fresh_value} if isinstance(fresh_value, list) else set()
        prep_lines = prep.get("lines") if prep else None
        limitations = [str(value) for value in prep_lines] if isinstance(prep_lines, list) else []
        pitch_kickoffs = (
            corroborated_kickoffs(self.football, start)
            if require_preparation and set(self.football.enabled) - fresh
            else {}
        )
        if require_preparation and not prep:
            limitations.append(
                "08.00 öncesi hazırlık eksik. Yalnız iki kaynağın doğruladığı saatler kullanılır."
            )
        if preview_key:
            limitations.append("İleriye dönük test · bilgi kesimi gerçek çalıştırma anıdır.")
        if request.recover_missing:
            limitations.append("Geciken günlük tahmin · bilgi kesimi gerçek çalıştırma anıdır.")
        with self.research.repository.sessions.begin() as db:
            db.execute(text("SELECT pg_advisory_xact_lock(913790440)"))
            saved = db.get(ResearchRow, key)
            if saved:
                return report(DailyRun.model_validate(saved.data))
            revision_of = None
            cohort = None
            if request.reevaluate_day:
                revision_of = f"daily-v2:{day}"
                original = db.get(ResearchRow, revision_of)
                if original is None or original.kind != "daily_football":
                    raise ValueError("The original morning research record is missing")
                previous = DailyRun.model_validate(original.data)
                end = min(end, previous.end)
                cohort = {row.fixture for row in previous.rows if row.kickoff and now < row.kickoff}
                if now >= end or not cohort:
                    raise ValueError("The morning cohort has no remaining pre-match window")
            grouped = self.research.rows(Request(), start)
            squads = squad_snapshots(db, self.football.current, start)
            counts_models = available(db, start)
            challenger = self.research_model(db, start, counts_models, primary=True)
            rolling_candidate = candidate_at(db, start, challenger)
            event_registry = (challenger.registry if challenger else None) or Registry.load()
            validation = Validation(db, start, event_registry)
            rows = []
            counts = dict.fromkeys(grouped, 0)
            quarantine = {}
            strength = {}
            upcoming = {
                league: [
                    item
                    for item in fixtures
                    if item.season == self.football.current
                    and item.result is None
                    and item.status in {"scheduled", "listed", "unknown"}
                    and (cohort is None or (item.kickoff and identity(item) in cohort))
                    and (not request.recover_missing or (item.kickoff and item.kickoff > now))
                    and (
                        start <= item.kickoff < end
                        if item.kickoff
                        else day <= item.source_date <= day + timedelta(days=1)
                    )
                ]
                for league, fixtures in grouped.items()
            }
            upcoming_ids = {identity(item) for items in upcoming.values() for item in items}
            details = match_evidence_many(
                self.football,
                upcoming_ids,
                start,
                fields=("detail", "lineups"),
            )
            statpal_context = statpal_lineup_context(db, upcoming_ids, start)
            expanded = live_vectors(
                self.football,
                grouped,
                [m for values in upcoming.values() for m in values],
                start,
                adaptive=bool(challenger and challenger.feature_schema == ADAPTIVE_FEATURE_VERSION),
                discovered=challenger.discovered_factors if challenger else (),
            )
            for league, fixtures in grouped.items():
                if not upcoming[league]:
                    continue
                state = pregame_state(fixtures, start)
                strength[league] = state.elo_gaps or {}
                for item in upcoming[league]:
                    counts[league] += 1
                    feature = state.feature(item, start, "prospective")
                    factors = self.findings(feature, details.get(feature.fixture, {}))
                    rest = rest_evidence(fixtures, item, start)
                    factors = [
                        finding
                        for finding in factors
                        if finding.factor not in {extra.factor for extra in rest}
                    ] + rest
                    contextual = contextual_findings(item, observed(item), squads.get(league, {}))
                    added = {entry.factor for entry in contextual}
                    factors = [entry for entry in factors if entry.factor not in added] + contextual
                    factors.extend(statpal_context.get(feature.fixture, ()))
                    findings, conflicts = synthesize(factors, start)
                    reason = (
                        "kickoff_unverified"
                        if not item.kickoff
                        else "preparation_unverified"
                        if require_preparation
                        and league not in fresh
                        and pitch_kickoffs.get(feature.fixture) != item.kickoff
                        else "conflicting_model_evidence"
                        if set(conflicts) & {"conflict:scoring", "conflict:home_away"}
                        else "late_run"
                        if now >= item.kickoff
                        else "insufficient_history"
                        if min(feature.home_games, feature.away_games) < 2
                        else "cup_regulation_unreviewed"
                        if league.startswith("uefa_")
                        and not (
                            item.stage == "LEAGUE_STAGE" or (item.stage or "").startswith("League,")
                        )
                        else None
                    )
                    prediction = DailyMatch(
                        fixture=identity(item),
                        opposition=(item.home.name, item.away.name),
                        competition=league,
                        kickoff=item.kickoff,
                        source=item.source.url,
                        observed_at=observed(item),
                        snapshot=feature,
                        factors=findings,
                        synthesis=conflicts,
                        abstention=reason,
                        count_forecasts=forecasts(
                            feature, counts_models.get(league, []), expanded[feature.fixture]
                        )
                        if reason is None
                        else [],
                        probabilities=categories(grid(*rates(feature))) if reason is None else {},
                        factor_review=assess(
                            feature,
                            expanded[feature.fixture],
                            findings,
                            reason is None,
                            challenger,
                            item.kickoff,
                        ),
                    )
                    flags = audit(prediction, start, end, now)
                    if flags:
                        quarantine[prediction.fixture] = flags
                    rows.append(prediction)
            reviews = build_reviews(
                self.football,
                grouped,
                {item.fixture for item in rows},
                start,
                strength,
                {item.fixture: item.snapshot.home_elo - item.snapshot.away_elo for item in rows},
            )
            rows = [
                match.model_copy(
                    update={
                        "scenario": reviews.get(match.fixture),
                        "contributions": contribution_record(
                            [
                                fact
                                for fact in match.factors
                                if f"conflict:{fact.factor}" not in match.synthesis
                            ],
                            bool(match.probabilities),
                            reviews.get(match.fixture),
                        ),
                    }
                )
                for match in rows
            ]
            created_at = max(now, clock()) if clock is not None else now
            if cohort is not None or request.recover_missing:
                rows = [item for item in rows if item.kickoff and created_at < item.kickoff]
                counts = dict.fromkeys(grouped, 0) | dict(
                    Counter(item.competition for item in rows)
                )
                quarantine = {
                    row.fixture: quarantine[row.fixture]
                    for row in rows
                    if row.fixture in quarantine
                }
            rows = [
                item.model_copy(
                    update={
                        "abstention": "late_run",
                        "probabilities": {},
                        "count_forecasts": [],
                        "contributions": contribution_record(item.factors, False, item.scenario),
                        "factor_review": assess(
                            item.snapshot,
                            expanded[item.fixture],
                            item.factors,
                            False,
                            challenger,
                            item.kickoff,
                        ),
                    }
                )
                if item.probabilities and item.kickoff and item.kickoff <= created_at
                else item
                for item in rows
            ]
            rows = [
                self.conclude(match, validation, event_registry, challenger, counts_models)
                for match in rows
            ]
            if rolling_candidate:
                rows = [
                    match.model_copy(
                        update={"adaptive_shadow": make_shadow(match, rolling_candidate)}
                    )
                    for match in rows
                ]
            pressure = Prepared(db, grouped, start, event_registry, football=self.football)
            fixtures_by_id = {
                identity(fixture): fixture for listed in upcoming.values() for fixture in listed
            }
            rows = pressure.prepare_rows(
                fixtures_by_id,
                rows,
                created_at,
                context_run,
                daily=preview_key is None,
            )
            created_at = max(created_at, clock()) if clock else created_at
            # Generation and persistence must both precede kickoff for every frozen forecast.
            rows = [
                match
                for match in rows
                if not (match.probabilities and match.kickoff and match.kickoff <= created_at)
            ]
            counts = dict.fromkeys(grouped, 0) | dict(Counter(item.competition for item in rows))
            quarantine = {
                row.fixture: quarantine[row.fixture] for row in rows if row.fixture in quarantine
            }
            for match in rows:
                pressure.freeze(
                    fixtures_by_id[match.fixture],
                    match,
                    key,
                    created_at,
                    daily=preview_key is None,
                )
            rows = [
                match.model_copy(
                    update={"conclusion": select_conclusion(match, validation, POLICY)}
                )
                for match in map(lambda row: apply_comparison(row, event_registry), rows)
            ]
            run = DailyRun(
                day=day,
                start=start,
                end=end,
                created_at=created_at,
                rows=rows,
                counts=counts,
                audit=quarantine,
                mode="prospective_test" if preview_key else "daily",
                record_key=key,
                revision_of=revision_of,
                limitations=limitations,
                evidence_version=11,
                preparation_required=require_preparation,
                event_registry=event_registry,
            )
            kind = (
                "context_validation_preview"
                if context_shadow_only
                else "daily_prospective_test"
                if preview_key
                else "daily_football"
            )
            self.store.put(db, key, kind, run.model_dump(mode="json"), created_at)
            return report(run)

    async def verify(self, context: AgentContext, request: DailyInput) -> DailyReport:
        context.require("football:daily-audit")
        request = self._scheduled_request(context, request)
        now = datetime.now(UTC)
        if context.workflow_id == "football_prospective_test" or request.day:
            with self.research.repository.sessions() as db:
                key = (
                    f"daily-preview:{context.run_id}"
                    if context.workflow_id == "football_prospective_test"
                    else f"daily-v2:{request.day}"
                )
                row = db.get(ResearchRow, key) or (
                    db.get(ResearchRow, f"daily-v1:{request.day}") if request.day else None
                )
                saved = [row.data] if row else []
        else:
            saved = self.store.latest("daily_football")
        if not saved:
            return DailyReport(
                title="Günlük bağımsız denetim",
                status="no_run",
                lines=["Denetlenecek günlük kayıt yok."],
            )
        run = DailyRun.model_validate(saved[0])
        if run.evidence_version < 9 and run.record_key:
            with self.research.repository.sessions() as db:
                prior = db.scalar(
                    select(ResearchRow)
                    .where(
                        ResearchRow.kind == "daily_audit",
                        ResearchRow.data["record_key"].astext == run.record_key,
                    )
                    .order_by(ResearchRow.created_at.desc())
                    .limit(1)
                )
            if prior is not None:
                return DailyReport(
                    title="Saklanan bağımsız denetim",
                    status="quarantined" if prior.data.get("flags") else "verified",
                    lines=[f"Denetlenen {len(run.rows)} maçın özgün denetimi saklanıyor."],
                )
        groups = self.research.rows(Request(), run.start)
        evidence = {identity(item): item for rows in groups.values() for item in rows}
        states = (
            {
                league: pregame_state(groups[league], run.start)
                for league in {item.competition for item in run.rows} & groups.keys()
            }
            if run.evidence_version >= 2
            else {}
        )
        with self.research.repository.sessions() as db:
            count_models = available(db, run.start)
            challenger = (
                self.research_model(db, run.start, count_models, primary=run.evidence_version >= 8)
                if run.evidence_version >= 7
                else freshest(db, run.start)
                if run.evidence_version >= 3
                else None
            )
            validation = (
                Validation(db, run.start, run.event_registry) if run.evidence_version >= 5 else None
            )
            rolling_candidate = (
                candidate_at(db, run.start, challenger) if run.evidence_version >= 9 else None
            )
        targets = [
            source for item in run.rows if (source := evidence.get(item.fixture)) is not None
        ]
        expanded = (
            live_vectors(
                self.football,
                groups,
                targets,
                run.start,
                adaptive=bool(challenger and challenger.feature_schema == ADAPTIVE_FEATURE_VERSION),
                discovered=challenger.discovered_factors if challenger else (),
            )
            if run.evidence_version >= 3
            else {}
        )
        prep = self.preparation(run.day, run.start) if run.preparation_required else None
        fresh = prep.get("fresh", []) if prep else []
        pitch = corroborated_kickoffs(self.football, run.start) if run.preparation_required else {}
        failures = dict(run.audit)
        if run.evidence_version >= 10 and run.event_registry:
            with self.research.repository.sessions() as db:
                pressure = Prepared(
                    db,
                    groups,
                    run.start,
                    run.event_registry,
                    football=self.football if run.evidence_version >= 11 else None,
                )
                for item in run.rows:
                    if source := evidence.get(item.fixture):
                        flags = pressure.audit(source, item, run.created_at)
                        if flags:
                            failures.setdefault(item.fixture, []).extend(flags)
        for item in run.rows:
            flags = [
                *failures.get(item.fixture, []),
                *audit(item, run.start, run.end, run.created_at),
            ]
            if item.fixture not in evidence or any(
                ref not in evidence for ref in item.snapshot.references
            ):
                flags.append("missing_point_in_time_source")
            if run.evidence_version >= 2:
                source = evidence.get(item.fixture)
                state = states.get(item.competition)
                if (
                    source is None
                    or state is None
                    or (
                        (source.home.name, source.away.name) != item.opposition
                        or source.kickoff != item.kickoff
                        or observed(source) != item.observed_at
                        or state.feature(source, run.start, "prospective") != item.snapshot
                    )
                ):
                    flags.append("unreproducible_feature_snapshot")
                if (
                    run.preparation_required
                    and item.probabilities
                    and (not isinstance(fresh, list) or item.competition not in fresh)
                    and pitch.get(item.fixture) != item.kickoff
                ):
                    flags.append("kickoff_freshness_not_verified")
                expected = (
                    forecasts(
                        item.snapshot,
                        count_models.get(item.competition, []),
                        expanded.get(item.fixture),
                    )
                    if item.probabilities
                    else []
                )
                if sorted(expected, key=lambda count: count.candidate) != sorted(
                    item.count_forecasts, key=lambda count: count.candidate
                ):
                    flags.append("unreproducible_count_forecast")
            if run.evidence_version >= 3:
                vector = expanded.get(item.fixture)
                if vector is None or any(
                    value.available_at > run.start for value in vector.measures.values()
                ):
                    flags.append("invalid_multi_factor_cutoff")
                elif item.factor_review != assess(
                    item.snapshot,
                    vector,
                    item.factors,
                    bool(item.probabilities),
                    challenger,
                    item.kickoff,
                ):
                    flags.append("unreproducible_multi_factor_evidence")
            if item.scenario:
                for team in item.scenario.teams:
                    past = [
                        evidence.get(ref)
                        for ref in [*team.fixtures, *(match.fixture for match in team.analogues)]
                    ]
                    if any(
                        match is None
                        or match.kickoff is None
                        or match.kickoff >= run.start
                        or match.status != "finished"
                        or not observed_before(match, run.start)
                        for match in past
                    ):
                        flags.append("scenario_evidence_after_cutoff")
                        break
            expected_conclusion = None
            if validation and run.evidence_version >= 7 and run.event_registry:
                reproduced = self.conclude(
                    item, validation, run.event_registry, challenger, count_models
                )
                if run.evidence_version >= 9 and item.adaptive_shadow != make_shadow(
                    reproduced, rolling_candidate
                ):
                    flags.append("unreproducible_rolling_candidate")
                if run.evidence_version >= 10:
                    reproduced = apply_comparison(reproduced, run.event_registry)
                    expected_conclusion = select_conclusion(reproduced, validation, POLICY)
                else:
                    expected_conclusion = reproduced.conclusion
                if reproduced.comparison != item.comparison:
                    flags.append("unreproducible_probability_provenance")
            elif validation:
                policy: SelectionPolicy = (
                    "calibrated-category-selection-v2"
                    if run.evidence_version >= 6
                    else "calibrated-category-selection-v1"
                )
                expected_conclusion = select_conclusion(item, validation, policy)
            if validation and item.conclusion != expected_conclusion:
                flags.append("unreproducible_category_conclusion")
            if flags:
                failures[item.fixture] = flags
        lines = [
            f"Denetlenen {len(run.rows)} · karantina {len(failures)}",
            "Sayısal tahmin ve sonuç seçimi · yerel, yeniden üretilebilir hesap ve denetim.",
        ]
        if failures:
            lines.append("Düzeltme · kaynak sürümü ve özellik kanıtını yeniden inceleyin.")
        with self.research.repository.sessions.begin() as db:
            self.store.put(
                db,
                f"daily-audit:{run.day}:{now.isoformat()}",
                "daily_audit",
                {
                    "day": run.day.isoformat(),
                    "mode": run.mode,
                    "record_key": run.record_key,
                    "flags": {key: [str(v) for v in values] for key, values in failures.items()},
                    "passed": list[JsonValue](
                        item.fixture for item in run.rows if item.fixture not in failures
                    ),
                },
                now,
            )
        if context.workflow_id in {"football_daily_research", "football_prospective_test"}:
            publishable = run.model_copy(
                update={
                    "rows": [item for item in run.rows if item.fixture not in failures],
                    "audit": failures,
                }
            )
            verified = report(publishable)
            owner_lines = render(
                publishable,
                {item.id: item.name for item in self.football.competitions},
                audited=True,
            )
            if self.research.router:
                with self.research.repository.sessions() as db:
                    owner = db.scalar(select(RunRow.owner_id).where(RunRow.id == context.run_id))
                if owner:
                    public_notes = await investigate_run(
                        publishable, self.research, owner, context.correlation_id
                    )
                    if public_notes:
                        owner_lines.extend(
                            (
                                "",
                                "Sınanacak futbol hipotezleri",
                                *public_notes,
                            )
                        )
            messages = message_pages(owner_lines)
            return verified.model_copy(
                update={
                    "lines": [*lines, *verified.lines],
                    "forecast_record": run.record_key,
                    "owner_messages": message_pages(
                        digest(run.model_copy(update={"audit": failures})).splitlines()
                    ),
                    "detail_messages": messages,
                    "status": "quarantined" if failures else "verified",
                }
            )
        return DailyReport(
            title="Günlük bağımsız denetim",
            status="quarantined" if failures else "verified",
            lines=lines,
        )

    async def performance(self, context: AgentContext, request: DailyInput) -> DailyReport:
        context.require("football:daily")
        from agentcore.domains.football.daily.evaluation import Settlement, current_evaluations
        from agentcore.domains.football.daily.evaluation_metrics import (
            category_scorecards,
            match_evaluation_lines,
            revision_metrics,
            summary_lines,
        )
        from agentcore.domains.football.daily.forecast_reports import available_reports
        from agentcore.domains.football.daily.learning_summary import (
            learning_lines,
            learning_summary,
        )
        from agentcore.domains.football.daily.outcomes import (
            ingest_recent_outcomes,
            official_settlements,
            record_settlements,
        )

        now = datetime.now(UTC)
        ingest_recent_outcomes(self.football, now)
        record_settlements(self.football, now)
        span = {"day": 1, "week": 7, "month": 30, "cumulative": None}[request.period]
        since = now - timedelta(days=span) if span else None
        through = None
        if request.day:
            since = datetime.combine(request.day, time(), ISTANBUL)
            through = since + timedelta(days=1)
        with self.research.repository.sessions() as db:
            snapshots = [
                Settlement.model_validate(row.data)
                for row in current_evaluations(
                    db, start=since, end=min(through, now) if through else now
                )
            ]
            snapshot_summary = summary_lines(
                snapshots, available_reports(db) if request.period == "day" else []
            )
            prior_period = []
            if since and span:
                prior_period = [
                    Settlement.model_validate(row.data)
                    for row in current_evaluations(
                        db, start=since - timedelta(days=span), end=since
                    )
                ]
            learning = learning_summary(db, now) if request.period == "day" else {}
            official = official_settlements(db, now)
            first: dict[str, tuple[DailyRun, DailyMatch]] = {}
            monitored = []
            revisions = {}
            for run, match in audited_matches(db, now):
                if through and (
                    match.kickoff is None or not (since and since <= match.kickoff < through)
                ):
                    continue
                if run.record_key and run.revision_of:
                    revisions[run.record_key] = run.revision_of
                prior = first.get(match.fixture)
                settled = official.get(match.fixture)
                if (
                    prior is None
                    or (not prior[1].probabilities and match.probabilities)
                    or (settled and run.record_key == settled.forecast)
                ):
                    first[match.fixture] = run, match
                if match.factor_review and (since is None or (match.kickoff or run.start) >= since):
                    monitored.append(match)
        revision_comparison = revision_metrics(snapshots, revisions)
        latest = {
            identity(row): row
            for rows in self.research.rows(Request(), now).values()
            for row in rows
        }
        grouped = defaultdict(list)
        per_league: Counter[str] = Counter()
        unresolved = abstained = eligible = 0
        outcome_status: Counter[str] = Counter()
        settlements: list[Payload] = []
        for run, row in first.values():
            if since and (row.kickoff or run.start) < since:
                continue
            eligible += 1
            if not row.probabilities:
                abstained += 1
                continue
            item = latest.get(row.fixture)
            saved = official.get(row.fixture)
            status = (
                "settled"
                if saved and saved.forecast == run.record_key
                else settlement_state(row, item, now)
            )
            if status == "settled" and (saved is None or saved.forecast != run.record_key):
                status = "pending_concordance"
            outcome_status[status] += 1
            actual = saved.score if saved and saved.forecast == run.record_key else None
            if actual is None or item is None:
                unresolved += 1
                continue
            per_league[row.competition] += 1
            expected = [
                sum(index * p for index, p in enumerate(row.probabilities[key]))
                for key in ("home_goals", "away_goals")
            ]
            half = saved.half_time if saved else item.result.half_time if item.result else None
            settlements.append(
                {
                    "fixture": row.fixture,
                    "record_key": run.record_key,
                    "model": row.model,
                    "competition": row.competition,
                    "created_at": run.created_at.isoformat(),
                    "goals": list(actual),
                    "half_time": list[JsonValue](half) if half is not None else None,
                    "expected_goals": list[JsonValue](expected),
                    "goal_residuals": list[JsonValue](
                        goal - predicted for goal, predicted in zip(actual, expected, strict=True)
                    ),
                    "expected_result": max(range(3), key=row.probabilities["result"].__getitem__),
                    "actual_result": targets(*actual)["result"],
                    "observed_at": observed(item).isoformat(),
                }
            )
            for category, target in targets(*actual).items():
                pair = (row.probabilities[category], target)
                grouped[category].append(pair)
                grouped[f"{row.competition}:{category}"].append(pair)
            for minimum in GOAL_THRESHOLDS:
                key = f"total_goals_at_least_{minimum}"
                distribution = list(goal_threshold(row.probabilities["total_goals"], minimum))
                pair = (distribution, int(sum(actual) >= minimum))
                grouped[key].append(pair)
                grouped[f"{row.competition}:{key}"].append(pair)
        settled_events = match_evidence_many(
            self.football,
            {str(settlement["fixture"]) for settlement in settlements},
            now,
            fields=("events",),
        )
        for settlement in settlements:
            event = settled_events.get(str(settlement["fixture"]), {}).get("events", {})
            if event.get("status") == "observed":
                settlement["event_record"] = {
                    "provider": "pitchapi",
                    "match": event.get("match"),
                    "observed_at": event.get("available_at"),
                }
        measured = {
            key: score(
                rows, count=key.rsplit(":", 1)[-1] in {"home_goals", "away_goals", "total_goals"}
            )
            for key, rows in grouped.items()
        }
        review = [
            key
            for key, value in sorted(measured.items())
            if value.count >= 30 and value.ece >= 0.10
        ]
        simulation = simulate()
        payload: Payload = {
            "period": request.period,
            "day": request.day.isoformat() if request.day else None,
            "eligible": eligible,
            "unresolved": unresolved,
            "outcome_status": {k: v for k, v in outcome_status.items()},
            "abstained": abstained,
            "settlements": list[JsonValue](settlements),
            "metrics": {key: value.model_dump(mode="json") for key, value in measured.items()},
            "calibration_review": list[JsonValue](review),
            "multifactor_research": score_research(self.football, monitored, latest, now),
            "snapshot_summary": list[JsonValue](snapshot_summary),
            "snapshot_comparison": revision_comparison,
            "category_scorecards": list[JsonValue](category_scorecards(snapshots, prior_period)),
            "learning": learning,
            "simulation": simulation.model_dump(mode="json"),
        }
        with self.research.repository.sessions.begin() as db:
            self.store.put(
                db,
                f"daily-performance:{request.period}:{now.isoformat()}",
                "daily_performance",
                payload,
                now,
            )
        period_label = {
            "day": "Günlük",
            "week": "Haftalık",
            "month": "Aylık",
            "cumulative": "Toplam",
        }[request.period]
        result_scores = measured.get("result")
        overview = (
            f"Ali, {period_label.lower()} futbol performansı. "
            f"Maç öncesi {eligible - abstained} olasılık kaydı var. "
            f"{abstained} maçta olasılık yayımlanmadı, {unresolved} maçın sonucu bekleniyor."
        )
        if result_scores:
            overview += (
                f" Gerçek sonuçla eşleşen {result_scores.count} maçta en olası yönün "
                f"isabet oranı %{100 * result_scores.accuracy:.1f}."
            )
        else:
            overview += " Gerçek sonuçla eşleşen değerlendirme henüz yok."
        overview += " Sentetik deneyler bu ölçüme dahil edilmedi."
        return DailyReport(
            owner_messages=message_pages(
                (snapshot_summary if snapshots else [overview])
                + (["", *learning_lines(learning)] if learning else [])
            ),
            detail_messages=message_pages(
                [
                    *snapshot_summary,
                    *match_evaluation_lines(
                        snapshots, {key: row.opposition for key, (_, row) in first.items()}
                    ),
                ]
            )
            if request.period == "day"
            else [],
            title=f"Futbol performansı · {request.period}",
            lines=[
                f"Aday {eligible} · çekimser {abstained} · sonuç bekleyen {unresolved}",
                f"Sonuç durumları · {dict(outcome_status)}",
                f"Olasılık kapsaması {((eligible - abstained) / eligible if eligible else 0):.1%}",
                *(
                    f"{key} · n={value.count} · doğruluk {value.accuracy:.3f} · "
                    f"Brier {value.brier:.3f} · log kayıp {value.log_loss:.3f} · "
                    f"kalibrasyon {value.ece:.3f}"
                    for key, value in sorted(measured.items())
                ),
                (
                    "Kalibrasyon inceleme kuyruğu · " + ", ".join(review)
                    if review
                    else "Kalibrasyon inceleme eşiğini aşan yeterli örnek yok."
                ),
                "Gerçek ileriye dönük ölçüm için sonuç bekleniyor."
                if not measured
                else "Sonuçlar kayıtlı maç öncesi tahminlerle eşlendi.",
                f"Sentetik · seed {simulation.seed} · n={simulation.samples} · "
                f"sanal net {simulation.net} · azami düşüş {simulation.max_drawdown} · "
                f"oynaklık {simulation.volatility:.3f} · "
                f"negatif %{100 * simulation.negative_frequency:.1f}",
            ],
            coverage=dict(per_league),
        )

    async def experiment(self, context: AgentContext, request: DailyInput) -> DailyReport:
        from agentcore.domains.football.research.goal_audit import study
        from agentcore.domains.football.research.hypotheses import study_hypotheses

        context.require("football:experiment")
        now = datetime.now(UTC)
        archive = self.research.rows(Request(), now)
        result = study(self.store, archive, self.football.current)
        hypotheses = study_hypotheses(self.football, archive, now)
        qualified = result["qualified_competitions"]
        return DailyReport(
            title="Aylık gol modeli karşılaştırması",
            lines=[
                f"Ayrı testi mümkün olan organizasyonlar {qualified}/{len(archive)}.",
                "Sonuç ve gol modelleri arşivde karşılaştırıldı. Üretim modeli korundu.",
                f"Ayrı tarihsel ilişki deneyleri {len(hypotheses['interactions'])}.",
            ],
        )


def rest_evidence(fixtures: list[Fixture], fixture: Fixture, cutoff: datetime) -> list[Finding]:
    if fixture.kickoff is None:
        return []
    evidence = []
    for club in (fixture.home, fixture.away):
        previous = max(
            (
                row
                for row in fixtures
                if row.kickoff
                and row.kickoff < cutoff
                and observed(row) <= cutoff
                and row.status == "finished"
                and club.id in {row.home.id, row.away.id}
            ),
            key=lambda row: row.kickoff or cutoff,
            default=None,
        )
        if previous is None or previous.kickoff is None:
            return []
        evidence.append(previous)
    minutes = [
        int((fixture.kickoff - (row.kickoff or cutoff)).total_seconds() // 60) for row in evidence
    ]
    source = "canonical:" + ":".join(identity(row) for row in evidence)
    return [
        Finding(
            factor="rest_days",
            specialist="environment",
            status="verified",
            source=source,
            observed_at=max(map(observed, evidence)),
            value=list[JsonValue](round(value / 1440, 2) for value in minutes),
        ),
        Finding(
            factor="congestion",
            specialist="environment",
            status="verified",
            source=source,
            observed_at=max(map(observed, evidence)),
            value=list[JsonValue](value <= 3 * 1440 for value in minutes),
        ),
    ]


def settlement_state(row: DailyMatch, item: Fixture | None, now: datetime) -> str:
    if item is None:
        return "unmatched"
    if item.status in {"cancelled", "abandoned", "postponed"}:
        return item.status
    if not item.kickoff or not row.kickoff:
        return "pending"
    if item.kickoff != row.kickoff:
        return "rescheduled"
    result_source = item.field_sources.get("result")
    result_at = result_source.retrieved_at if result_source else observed(item)
    if not row.kickoff < result_at <= now or label(item) is None:
        return "pending"
    return "settled"


def report(run: DailyRun) -> DailyReport:
    missing = Counter(f.factor for row in run.rows for f in row.factors if f.status == "missing")
    predicted = [row for row in run.rows if row.probabilities]
    lines = [
        "Canlı ileriye dönük test" if run.mode == "prospective_test" else "Günlük araştırma",
        *run.limitations,
        f"Pencere {run.start.astimezone(ISTANBUL):%d.%m %H:%M}–"
        f"{run.end.astimezone(ISTANBUL):%d.%m %H:%M} İstanbul",
        "Kapsam · " + " · ".join(f"{k} {v}" for k, v in sorted(run.counts.items())),
        f"Olasılık {len(predicted)} · çekimser {len(run.rows) - len(predicted)} · "
        f"karantina {len(run.audit)}",
        "Model · " + MODEL + " · kategoriler " + ", ".join(CATEGORIES),
        "Yetersiz etiket · " + ", ".join(BLOCKED),
        "Eksik bağlam · " + ", ".join(f"{k} ({v})" for k, v in sorted(missing.items())),
    ]
    for row in run.rows:
        line = f"{row.opposition[0]} – {row.opposition[1]} · {row.competition}"
        if row.probabilities:
            probabilities = row.probabilities
            line += (
                " · 1/X/2 "
                + " / ".join(f"%{p * 100:.1f}" for p in probabilities["result"])
                + f" · KG %{100 * probabilities['both_score'][1]:.1f}"
                + f" · belirsizlik %{100 * (1 - max(probabilities['result'])):.1f}"
            )
        else:
            line += " · " + str(row.abstention)
        lines.append(line)
        for fact in row.factors:
            if fact.status == "verified" and fact.factor in {
                "referee",
                "venue",
                "formation",
                "rest_days",
                "congestion",
            }:
                lines.append(f"  {fact.factor} · {fact.value}")
    return DailyReport(
        title="Günlük futbol araştırması ve bağımsız denetim", lines=lines, coverage=run.counts
    )
