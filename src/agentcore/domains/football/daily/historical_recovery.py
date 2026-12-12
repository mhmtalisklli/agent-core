"""Evaluate an interrupted snapshot without changing its audit or the production scorecard."""

from datetime import UTC, date, datetime
from hashlib import sha256
from json import dumps
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from agentcore.contracts import Contract, Payload, RunStatus
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.error_research import record_errors
from agentcore.domains.football.daily.evaluation import (
    Settlement,
    current_evaluations,
    record_evaluations,
)
from agentcore.domains.football.daily.outcomes import score_conflicts
from agentcore.domains.football.daily.service import DailyMatch, DailyRun, observed
from agentcore.domains.football.repositories import ObservationRow, identity
from agentcore.domains.football.research.events import Registry
from agentcore.domains.football.research.forecast_values import saved_values
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.persistence.models import AttemptRow, RunRow

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

MANIFEST = "forecast_recovery_manifest"


class Recovery(Contract):
    forecast: str
    origin_run: str
    snapshot_sha256: str
    eligible: list[str]
    abstained: list[str]
    quarantined: dict[str, str]
    retrospective: bool = True
    independent_audit: str = "absent"
    delivery: str = "unverified"


def fingerprint(payload: Payload) -> str:
    return sha256(dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def observations(
    db: Session, football: "FootballService", ids: set[str], at: datetime
) -> dict[str, Fixture]:
    return {
        row.identity: Fixture.model_validate(row.payload)
        for row in db.scalars(
            football.repository.current(
                ObservationRow.identity.in_(ids), ObservationRow.observed_at <= at
            )
        )
    }


def exclusion(
    run: DailyRun, match: DailyMatch, sources: dict[str, Fixture], registry: Registry
) -> str | None:
    source = sources.get(match.fixture)
    if match.fixture in run.audit:
        return "original_quarantine"
    if (
        source is None
        or identity(source) != match.fixture
        or source.competition != match.competition
        or source.kickoff != match.kickoff
        or observed(source) > run.start
        or source.result is not None
        or source.status not in {"listed", "scheduled", "unknown"}
        or (source.home.name, source.away.name) != match.opposition
        or not set(match.snapshot.references) <= sources.keys()
    ):
        return "pre_match_source_identity_unverified"
    if (
        not match.kickoff
        or not run.start <= run.created_at < match.kickoff < run.end
        or match.snapshot.mode != "prospective"
        or match.snapshot.fixture != match.fixture
        or match.snapshot.competition != match.competition
        or match.snapshot.cutoff != run.start
        or max(match.observed_at, match.snapshot.available_at) > run.start
    ):
        return "pre_match_provenance_unverified"
    if not list(saved_values(match, registry, {})):
        return "forecast_values_missing"
    return None


def register(
    db: Session, football: "FootballService", day: date, origin: UUID, now: datetime
) -> ResearchRow:
    key = f"daily-v2:{day}"
    manifest_key = f"forecast-recovery:{key}"
    if existing := db.get(ResearchRow, manifest_key):
        if existing.data["origin_run"] != str(origin):
            raise ValueError("The recovery origin is immutable")
        return existing
    row = db.get(ResearchRow, key)
    workflow = db.get(RunRow, origin)
    if (
        not row
        or row.kind != "daily_football"
        or not workflow
        or workflow.workflow_id != "football_daily_research"
        or workflow.status not in {RunStatus.CANCELLED, RunStatus.FAILED}
    ):
        raise ValueError("An interrupted daily research record is required")
    run = DailyRun.model_validate(row.data)
    attempts = db.scalars(
        select(AttemptRow).where(AttemptRow.run_id == origin, AttemptRow.status == "succeeded")
    ).all()
    if (
        run.day != day
        or run.record_key != key
        or run.end > now
        or row.created_at != run.created_at
        or not any(
            a.node_id == "research"
            and a.finished_at
            and a.started_at <= row.created_at <= a.finished_at
            for a in attempts
        )
        or any(a.node_id == "verify" for a in attempts)
        or db.scalar(
            select(ResearchRow.key)
            .where(ResearchRow.kind == "daily_audit", ResearchRow.data["record_key"].astext == key)
            .limit(1)
        )
    ):
        raise ValueError("No matching interrupted run with missing independent audit")
    ids = {m.fixture for m in run.rows}
    ids.update(reference for m in run.rows for reference in m.snapshot.references)
    sources = observations(db, football, ids, run.start)
    registry = run.event_registry or Registry.load()
    proof = Recovery(
        forecast=key,
        origin_run=str(origin),
        snapshot_sha256=fingerprint(row.data),
        eligible=[],
        abstained=[],
        quarantined={},
    )
    for match in run.rows:
        if match.fixture in run.audit:
            proof.quarantined[match.fixture] = "original_quarantine"
        elif match.abstention and not match.probabilities:
            proof.abstained.append(match.fixture)
        elif reason := exclusion(run, match, sources, registry):
            proof.quarantined[match.fixture] = reason
        else:
            proof.eligible.append(match.fixture)
    ResearchStore.put(db, manifest_key, MANIFEST, proof.model_dump(mode="json"), now)
    inserted = db.get(ResearchRow, manifest_key)
    assert inserted is not None
    return inserted


def reconcile_recoveries(
    db: Session,
    football: "FootballService",
    now: datetime,
    conflicts: dict[str, datetime],
    *,
    only: ResearchRow | None = None,
) -> dict[str, int]:
    manifests = (
        [only]
        if only is not None
        else db.scalars(
            select(ResearchRow).where(ResearchRow.kind == MANIFEST, ResearchRow.created_at <= now)
        ).all()
    )
    snapshots = 0
    recovered = []
    for record in manifests:
        proof = Recovery.model_validate(record.data)
        source = db.get(ResearchRow, proof.forecast)
        if source is None or fingerprint(source.data) != proof.snapshot_sha256:
            continue
        run = DailyRun.model_validate(source.data)
        matches = [(run, m) for m in run.rows if m.fixture in proof.eligible]
        actuals = observations(db, football, set(proof.eligible), now)
        snapshots += record_evaluations(
            db, football, matches, actuals, conflicts, now, recovery_manifest=record.key
        )
        recovered.extend(matches)
    errors, tasks = record_errors(db, recovered, now, recovery=True)
    return {"recovery_snapshots": snapshots, "recovery_errors": errors, "recovery_tasks": tasks}


def recover(football: "FootballService", day: date, origin: UUID) -> Payload:
    now = datetime.now(UTC)
    with football.repository.sessions.begin() as db:
        db.execute(text("SELECT pg_advisory_xact_lock(913790444)"))
        record = register(db, football, day, origin, now)
        proof = Recovery.model_validate(record.data)
        changes = reconcile_recoveries(db, football, now, score_conflicts(db, now), only=record)
        actuals = list(current_evaluations(db, forecast=proof.forecast, recovery=True))
        settled = sum(
            Settlement.model_validate(row.data).outcome.state == "settled" for row in actuals
        )
        return {
            "forecast": proof.forecast,
            "snapshot_sha256": proof.snapshot_sha256,
            "audit": proof.independent_audit,
            "eligible": len(proof.eligible),
            "abstained": len(proof.abstained),
            "quarantined": len(proof.quarantined),
            "settled": settled,
            "pending": len(proof.eligible) - settled,
            **changes,
        }
