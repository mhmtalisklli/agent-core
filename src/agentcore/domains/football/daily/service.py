"""Local daily research lifecycle and append-only research memory."""

from collections import Counter, defaultdict
from datetime import UTC, date, datetime, time, timedelta
from math import log
from statistics import mean
from time import monotonic
from typing import TYPE_CHECKING, Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, Field, JsonValue
from sqlalchemy import select, text

from agentcore.contracts import AgentContext, Contract, Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.evidence import (
    FACTOR_GROUPS,
    FACTOR_VERSION,
    Finding,
    synthesize,
)
from agentcore.domains.football.daily.math import (
    BLOCKED,
    CATEGORIES,
    MODEL,
    categories,
    score,
    simulate,
    targets,
    valid,
)
from agentcore.domains.football.pitch_bulk import match_evidence
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.evaluation import metrics, partition, temperature
from agentcore.domains.football.research.features import Feature, FeatureState, label, replay
from agentcore.domains.football.research.models import grid, outcome, rates
from agentcore.domains.football.research.service import Request, Research
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.platform.models import OccurrenceRow

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

ISTANBUL = ZoneInfo("Europe/Istanbul")
EXPERIMENT = "poisson-temperature-result-v1"


class DailyInput(Contract):
    day: date | None = None
    period: Literal["day", "week", "month", "cumulative"] = "day"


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


class DailyRun(Contract):
    day: date
    start: AwareDatetime
    end: AwareDatetime
    created_at: AwareDatetime
    rows: list[DailyMatch]
    counts: dict[str, int]
    factor_version: str = FACTOR_VERSION
    audit: dict[str, list[str]] = Field(default_factory=dict)


class DailyReport(Contract):
    title: str
    status: str = "verified"
    lines: list[str]
    coverage: dict[str, int] = Field(default_factory=dict)


def window(day: date) -> tuple[datetime, datetime]:
    return tuple_to_utc(day), tuple_to_utc(day + timedelta(days=1))


def tuple_to_utc(day: date) -> datetime:
    return datetime.combine(day, time(8), ISTANBUL).astimezone(UTC)


def observed(item: Fixture) -> datetime:
    return max(
        item.source.retrieved_at,
        item.corroboration.retrieved_at if item.corroboration else item.source.retrieved_at,
    )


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

    def findings(self, fixture: Fixture, feature: Feature, cutoff: datetime) -> list[Finding]:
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
        evidence = match_evidence(self.football, identity(fixture), cutoff)
        for field, factors in (
            ("lineups", ("starting_lineups", "formation")),
            ("detail", ("referee", "venue")),
        ):
            record = evidence.get(field, {})
            data, timestamp = record.get("data"), record.get("available_at")
            if not isinstance(data, dict) or not isinstance(timestamp, str):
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

    async def daily(self, context: AgentContext, request: DailyInput) -> DailyReport:
        context.require("football:daily")
        return self.run(self._scheduled_request(context, request), datetime.now(UTC))

    def _scheduled_request(self, context: AgentContext, request: DailyInput) -> DailyInput:
        with self.research.repository.sessions() as db:
            scheduled = db.scalar(
                select(OccurrenceRow.scheduled_at).where(OccurrenceRow.run_id == context.run_id)
            )
        if scheduled and request.day is None:
            return request.model_copy(update={"day": scheduled.astimezone(ISTANBUL).date()})
        return request

    def run(self, request: DailyInput, now: datetime) -> DailyReport:
        day = request.day or now.astimezone(ISTANBUL).date()
        start, end = window(day)
        if now < start:
            raise ValueError("Daily cutoff has not opened")
        key = f"daily-v1:{day}"
        with self.research.repository.sessions.begin() as db:
            db.execute(text("SELECT pg_advisory_xact_lock(913790440)"))
            saved = db.get(ResearchRow, key)
            if saved:
                return report(DailyRun.model_validate(saved.data))
            grouped = self.research.rows(Request(), start)
            rows = []
            counts = dict.fromkeys(grouped, 0)
            quarantine = {}
            for league, fixtures in grouped.items():
                state = FeatureState()
                for item in sorted(fixtures, key=lambda row: (row.source_date, identity(row))):
                    if item.source_date < start.date() and observed(item) <= start:
                        state.update(item)
                for item in fixtures:
                    if (
                        item.season != self.football.current
                        or item.result
                        or item.status not in {"scheduled", "listed", "unknown"}
                    ):
                        continue
                    if not (
                        start <= item.kickoff < end
                        if item.kickoff
                        else day <= item.source_date <= day + timedelta(days=1)
                    ):
                        continue
                    counts[league] += 1
                    feature = state.feature(item, start, "prospective")
                    findings, conflicts = synthesize(self.findings(item, feature, start), start)
                    reason = (
                        "kickoff_unverified"
                        if not item.kickoff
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
                        probabilities=categories(grid(*rates(feature))) if reason is None else {},
                    )
                    flags = audit(prediction, start, end, now)
                    if flags:
                        quarantine[prediction.fixture] = flags
                    else:
                        rows.append(prediction)
            run = DailyRun(
                day=day,
                start=start,
                end=end,
                created_at=now,
                rows=rows,
                counts=counts,
                audit=quarantine,
            )
            self.store.put(db, key, "daily_football", run.model_dump(mode="json"), now)
            return report(run)

    async def verify(self, context: AgentContext, request: DailyInput) -> DailyReport:
        context.require("football:daily-audit")
        request = self._scheduled_request(context, request)
        now = datetime.now(UTC)
        if request.day:
            with self.research.repository.sessions() as db:
                row = db.get(ResearchRow, f"daily-v1:{request.day}")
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
        evidence = {
            identity(item): item
            for rows in self.research.rows(Request(), run.start).values()
            for item in rows
        }
        failures = dict(run.audit)
        for item in run.rows:
            flags = audit(item, run.start, run.end, run.created_at)
            if item.fixture not in evidence or any(
                ref not in evidence for ref in item.snapshot.references
            ):
                flags.append("missing_point_in_time_source")
            if flags:
                failures[item.fixture] = flags
        lines = [
            f"Denetlenen {len(run.rows)} · karantina {len(failures)}",
            "Lisans ve veri aktarımı · mevcut yerel kaynaklar, harici çıkarım yok.",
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
                    "flags": {key: [str(v) for v in values] for key, values in failures.items()},
                },
                now,
            )
        if context.workflow_id == "football_daily_research":
            verified = report(
                run.model_copy(
                    update={
                        "rows": [item for item in run.rows if item.fixture not in failures],
                        "audit": failures,
                    }
                )
            )
            return verified.model_copy(
                update={
                    "lines": [*lines, *verified.lines],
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
        now = datetime.now(UTC)
        span = {"day": 1, "week": 7, "month": 30, "cumulative": None}[request.period]
        since = now - timedelta(days=span) if span else None
        with self.research.repository.sessions() as db:
            rejected: set[tuple[str, str]] = set()
            for finding in db.scalars(select(ResearchRow).where(ResearchRow.kind == "daily_audit")):
                flags = finding.data["flags"]
                if isinstance(flags, dict):
                    rejected.update((str(finding.data["day"]), fixture) for fixture in flags)
            runs = [
                DailyRun.model_validate(row.data)
                for row in db.scalars(
                    select(ResearchRow).where(ResearchRow.kind == "daily_football")
                )
            ]
        latest = {
            identity(row): row
            for rows in self.research.rows(Request(), now).values()
            for row in rows
        }
        grouped = defaultdict(list)
        per_league: Counter[str] = Counter()
        unresolved = abstained = eligible = 0
        settlements: list[JsonValue] = []
        seen: set[str] = set()
        for run in sorted(runs, key=lambda row: row.start, reverse=True):
            if since and run.end <= since:
                continue
            for row in run.rows:
                if row.fixture in seen or (run.day.isoformat(), row.fixture) in rejected:
                    continue
                seen.add(row.fixture)
                eligible += 1
                if not row.probabilities:
                    abstained += 1
                    continue
                item = latest.get(row.fixture)
                actual = label(item) if item and row.kickoff and row.kickoff < now else None
                if actual is None or item is None:
                    unresolved += 1
                    continue
                per_league[row.competition] += 1
                settlements.append(
                    {
                        "fixture": row.fixture,
                        "run": run.day.isoformat(),
                        "goals": list(actual),
                        "observed_at": observed(item).isoformat(),
                    }
                )
                for category, target in targets(*actual).items():
                    pair = (row.probabilities[category], target)
                    grouped[category].append(pair)
                    grouped[f"{row.competition}:{category}"].append(pair)
        measured = {key: score(rows) for key, rows in grouped.items()}
        review = [
            key
            for key, value in sorted(measured.items())
            if value.count >= 30 and value.ece >= 0.10
        ]
        simulation = simulate()
        payload: Payload = {
            "period": request.period,
            "eligible": eligible,
            "unresolved": unresolved,
            "abstained": abstained,
            "settlements": settlements,
            "metrics": {key: value.model_dump(mode="json") for key, value in measured.items()},
            "calibration_review": list[JsonValue](review),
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
        return DailyReport(
            title=f"Futbol performansı · {request.period}",
            lines=[
                f"Aday {eligible} · çekimser {abstained} · sonuç bekleyen {unresolved}",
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
        context.require("football:experiment")
        started = monotonic()
        archive = self.research.rows(Request())
        archive = {
            key: [
                row
                for row in rows
                if row.season != self.football.current
                and row.source.provider == "openfootball"
                and row.corroboration is None
            ]
            for key, rows in archive.items()
        }
        dataset = self.research.hash_rows(archive)
        key = f"daily-exp:{EXPERIMENT}:{dataset}"
        with self.research.repository.sessions.begin() as db:
            db.execute(text("SELECT pg_advisory_xact_lock(913790441)"))
            saved = db.get(ResearchRow, key)
            if saved:
                return DailyReport.model_validate(saved.data["report"])
            results: Payload = {}
            lines = []
            for league, fixtures in archive.items():
                train, val, test = partition(
                    [
                        row
                        for row in replay(fixtures)
                        if min(row.feature.home_games, row.feature.away_games) >= 2
                    ]
                )
                if min(len(train), len(val), len(test)) < 30:
                    continue
                # Tune only on validation; the comparator has no fitted coefficients.
                validation = [(row, outcome(grid(*rates(row.feature)))) for row in val]
                t = min(
                    (0.8, 1.0, 1.2, 1.4, 1.6),
                    key=lambda scale: mean(
                        -log(temperature(p, scale)[row.outcome]) for row, p in validation
                    ),
                )
                baseline = [(row, outcome(grid(*rates(row.feature)))) for row in test]
                a = metrics(baseline)
                b = metrics([(row, temperature(p, t)) for row, p in baseline])
                results[league] = {
                    "train": len(train),
                    "validation": len(val),
                    "test": len(test),
                    "temperature": t,
                    "baseline": a.model_dump(mode="json"),
                    "challenger": b.model_dump(mode="json"),
                    "decision": "candidate_only" if b.log_loss < a.log_loss else "retain_baseline",
                }
                lines.append(
                    f"{league} · n={len(test)} · temel {a.log_loss:.3f} · aday {b.log_loss:.3f}"
                )
            lines += [
                "Arşiv simülasyonu · aday sürüm devreye alınmadı.",
                "İleriye dönük gölge örneği ve sahip onayı bekleniyor.",
            ]
            result = DailyReport(title="Aylık temel model ve aday karşılaştırması", lines=lines)
            self.store.put(
                db,
                key,
                "daily_experiment",
                {
                    "version": EXPERIMENT,
                    "dataset": dataset,
                    "results": results,
                    "elapsed_ms": int(1000 * (monotonic() - started)),
                    "promotion": "requires_owner_and_prospective_review",
                    "hypothesis": "validation_temperature_reduces_result_log_loss",
                    "report": result.model_dump(mode="json"),
                },
                datetime.now(UTC),
            )
            return result


def report(run: DailyRun) -> DailyReport:
    missing = Counter(f.factor for row in run.rows for f in row.factors if f.status == "missing")
    predicted = [row for row in run.rows if row.probabilities]
    lines = [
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
            if fact.status == "verified" and fact.factor in {"referee", "venue", "formation"}:
                lines.append(f"  {fact.factor} · {fact.value}")
    return DailyReport(
        title="Günlük futbol araştırması ve bağımsız denetim", lines=lines, coverage=run.counts
    )
