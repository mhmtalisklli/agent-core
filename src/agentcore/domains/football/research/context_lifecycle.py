"""Serialized, append-only promotion and rollback of coherent model families."""

from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, ValidationError
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.daily.math import Scores
from agentcore.domains.football.research.context_decision import Decision, Pair, assess
from agentcore.domains.football.research.context_model import (
    FAMILIES,
    TARGETS,
    VERSION,
    Artifact,
    Family,
    fingerprint,
)
from agentcore.domains.football.research.context_training import ARTIFACT, STUDY
from agentcore.domains.football.research.events import Registry
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.platform.events import EventKind, record

TRANSITION = "context_model_transition"
POLICY = "context_promotion_control"
COHORT = "context_shadow_cohort"
DECISION = "context_model_decision"
SHADOW = "context_frozen_forecast"
PROGRESS = "context_model_progress"
OBSERVATION = timedelta(days=42)
SETTLEMENT = timedelta(days=4)
COOLDOWN = timedelta(days=28)
INCUMBENT = "existing_daily_champion"
type Action = Literal["activated", "rolled_back", "suspended"]


class ModelRef(Contract):
    artifact: str
    weights: str
    activated_at: AwareDatetime | None = None

    @classmethod
    def of(cls, artifact: Artifact) -> "ModelRef":
        return cls(artifact=artifact.key(), weights=artifact.weight_hash())


class Cohort(Contract):
    family: Family
    number: int
    model: ModelRef
    champion: ModelRef | None
    start: AwareDatetime
    end: AwareDatetime
    due: AwareDatetime

    def key(self) -> str:
        return f"context-cohort:{self.family}:{self.number}"


class Review(Contract):
    cohort: str
    evaluation: Decision
    population: tuple[str, ...]
    cohort_digest: str
    comparator_artifacts: tuple[str, ...]
    scorecards: dict[str, dict[str, Scores]] = {}
    monitor: bool = False
    activation: str | None = None


class Transition(Contract):
    family: Family
    sequence: int
    action: Action
    at: AwareDatetime
    previous: ModelRef | None
    current: ModelRef | None
    rollback: ModelRef | None
    reason: str
    cooldown_until: AwareDatetime | None = None
    review: Review | None = None

    def key(self) -> str:
        return f"context-transition:{self.family}:{self.sequence}"


def lock(db: Session) -> None:
    db.execute(text("SELECT pg_advisory_xact_lock(913790471)"))


def latest(
    db: Session, kind: str, now: datetime, family: Family | None = None
) -> ResearchRow | None:
    query = select(ResearchRow).where(ResearchRow.kind == kind, ResearchRow.created_at <= now)
    if family is not None:
        query = query.where(ResearchRow.data["family"].astext == family)
    return db.scalar(query.order_by(ResearchRow.created_at.desc(), ResearchRow.key.desc()).limit(1))


def active(db: Session, family: Family, now: datetime) -> Transition | None:
    row = latest(db, TRANSITION, now, family)
    return Transition.model_validate(row.data) if row else None


def stopped(db: Session, now: datetime) -> bool:
    row = latest(db, POLICY, now)
    return bool(row and row.data.get("paused") is True)


def control(db: Session, now: datetime, paused: bool) -> bool:
    lock(db)
    if paused == stopped(db, now):
        return False
    ResearchStore.put(db, f"context-control:{now.isoformat()}", POLICY, {"paused": paused}, now)
    return True


def verified(
    db: Session, ref: ModelRef, now: datetime, registry: Registry, family: Family
) -> tuple[Artifact | None, str | None]:
    row = db.get(ResearchRow, ref.artifact)
    if not row or row.kind != ARTIFACT or row.created_at > now:
        return None, "artifact_missing"
    try:
        model = Artifact.model_validate(row.data)
        if model.key() != row.key or model.weight_hash() != ref.weights or model.family != family:
            return None, "artifact_fingerprint_mismatch"
        if reason := model.check(now, registry.fingerprint()):
            return None, reason
        provenance = db.get(ResearchRow, f"context-study:{model.dataset}")
        if provenance is None or provenance.kind != STUDY or provenance.created_at > now:
            return None, "missing_training_provenance"
        sources = provenance.data.get(
            "rights_sources", [provenance.data.get("verified_ongoing_rights")]
        )
        if (
            provenance.data.get("artifact") != ref.artifact
            or provenance.data.get("weights") != ref.weights
            or not isinstance(sources, list)
            or not all(isinstance(source, str) for source in sources)
            or set(sources) != {right.source for right in model.rights}
        ):
            return None, "missing_training_provenance"
    except (ValidationError, ValueError):
        return None, "artifact_invalid"
    return model, None


def transition(
    db: Session,
    family: Family,
    previous: Transition | None,
    now: datetime,
    *,
    action: Action,
    current: ModelRef | None,
    rollback: ModelRef | None,
    reason: str,
    review: Review | None,
    run: UUID | None,
) -> Transition:
    event = Transition(
        family=family,
        sequence=previous.sequence + 1 if previous else 1,
        action=action,
        at=now,
        previous=previous.current if previous else None,
        current=current,
        rollback=rollback,
        reason=reason,
        review=review,
        cooldown_until=now + COOLDOWN if action != "activated" else None,
    )
    payload = event.model_dump(mode="json")
    ResearchStore.put(db, event.key(), TRANSITION, payload, now)
    summary: Payload = {
        "family": family,
        "action": action,
        "reason": reason,
        "severity": ("normal" if action == "activated" else "high"),
        "run": str(run) if run else None,
    }
    if review:
        evaluation = review.evaluation
        summary.update(
            matches=evaluation.paired,
            dates=evaluation.dates,
            loss_delta=evaluation.family_delta,
        )
    record(
        db,
        event.key(),
        EventKind.FOOTBALL_MODEL,
        "football_model_lifecycle",
        now,
        summary,
        notify=run is not None,
    )
    return event


def fallback(
    db: Session,
    state: Transition,
    now: datetime,
    registry: Registry,
    reason: str,
    run: UUID | None,
    review: Review | None = None,
) -> Transition:
    lock(db)
    head = active(db, state.family, now)
    if head != state:
        return head or state
    target = state.rollback
    if target and verified(db, target, now, registry, state.family)[0] is None:
        target = None
    return transition(
        db,
        state.family,
        state,
        now,
        action="rolled_back" if target or review else "suspended",
        current=target.model_copy(update={"activated_at": now}) if target else None,
        rollback=None,
        reason=reason,
        review=review,
        run=run,
    )


def pending(db: Session, family: Family, now: datetime) -> Cohort | None:
    row = latest(db, COHORT, now, family)
    if row is None or db.get(ResearchRow, f"context-review:{row.key}") is not None:
        return None
    return Cohort.model_validate(row.data)


def enroll(db: Session, artifact: Artifact, now: datetime, registry: Registry) -> Cohort | None:
    lock(db)
    family = artifact.family
    state = active(db, family, now)
    row = latest(db, COHORT, now, family)
    previous = Cohort.model_validate(row.data) if row else None
    model = ModelRef.of(artifact)
    if (
        (state and state.cooldown_until and state.cooldown_until > now)
        or (state and state.current and state.current.weights == model.weights)
        or pending(db, family, now)
        or verified(db, model, now, registry, family)[0] is None
    ):
        return None
    # Every artifact and weight set has only one prospective look even after a re-fit.
    if db.scalar(
        select(ResearchRow.key)
        .where(
            ResearchRow.kind == COHORT,
            ResearchRow.data["family"].astext == family,
            ResearchRow.data["model"]["weights"].astext == model.weights,
        )
        .limit(1)
    ):
        return None
    duration = OBSERVATION if family != "red_cards" else OBSERVATION + timedelta(days=14)
    cohort = Cohort(
        family=family,
        number=previous.number + 1 if previous else 1,
        model=model,
        champion=state.current if state else None,
        start=now,
        end=now + duration,
        due=now + duration + SETTLEMENT,
    )
    ResearchStore.put(db, cohort.key(), COHORT, cohort.model_dump(mode="json"), now)
    return cohort


def supersede_unusable_open_cohort(db: Session, artifact: Artifact, now: datetime) -> bool:
    """Allow a new rights-eligible cohort without rescoring or editing old forecasts."""
    lock(db)
    old = pending(db, artifact.family, now)
    if not old or old.model.artifact == artifact.key():
        return False
    row = db.get(ResearchRow, old.model.artifact)
    if row is None:
        return False
    old_model = Artifact.model_validate(row.data)
    if set(rule.source for rule in old_model.rights) >= set(
        rule.source for rule in artifact.rights
    ):
        return False
    count = db.scalar(
        select(func.count())
        .select_from(ResearchRow)
        .where(
            ResearchRow.kind == SHADOW,
            ResearchRow.data["cohort"].astext == old.key(),
            ResearchRow.data["promotion_eligible"].astext == "true",
        )
    )
    if count:
        return False
    ResearchStore.put(
        db,
        f"context-review:{old.key()}",
        DECISION,
        {
            "family": old.family,
            "cohort": old.key(),
            "evaluation": {
                "status": "rejected",
                "reasons": ["rights_expansion_replaced_empty_cohort"],
                "paired": 0,
                "eligible": 0,
            },
        },
        now,
    )
    return True


def finish(
    db: Session,
    cohort: Cohort,
    rows: list[Pair],
    eligible: int,
    comparator_artifacts: tuple[str, ...],
    now: datetime,
    registry: Registry,
    run: UUID | None,
    scorecards: dict[str, dict[str, Scores]],
    *,
    corrupt: bool = False,
) -> Review | None:
    lock(db)
    key = f"context-review:{cohort.key()}"
    if now < cohort.due or pending(db, cohort.family, now) != cohort:
        return None
    state = active(db, cohort.family, now)
    _, problem = verified(db, cohort.model, now, registry, cohort.family)
    comparator_changed = (state.current if state else None) != cohort.champion
    evaluation = assess(cohort.family, rows, eligible, cohort.number)
    safeguards = tuple(
        code
        for code in (
            problem,
            "champion_changed" if comparator_changed else None,
            "more_than_one_incumbent_model" if len(comparator_artifacts) > 1 else None,
            "emergency_promotion_stop" if stopped(db, now) else None,
            "invalid_frozen_forecast" if corrupt else None,
            "rollback_cooldown"
            if state and state.cooldown_until and now < state.cooldown_until
            else None,
        )
        if code is not None
    )
    if safeguards:
        evaluation = evaluation.model_copy(
            update={"status": "rejected", "reasons": safeguards + evaluation.reasons}
        )
    review = Review(
        cohort=cohort.key(),
        evaluation=evaluation,
        population=tuple(sorted(row.fixture for row in rows)),
        cohort_digest=fingerprint(
            [
                (row.fixture, row.actual, row.candidate, row.champion)
                for row in sorted(rows, key=lambda row: row.fixture)
            ]
        ),
        comparator_artifacts=comparator_artifacts,
        scorecards=scorecards,
    )
    ResearchStore.put(
        db, key, DECISION, review.model_dump(mode="json") | {"family": cohort.family}, now
    )
    if evaluation.status == "eligible":
        transition(
            db,
            cohort.family,
            state,
            now,
            action="activated",
            current=cohort.model.model_copy(update={"activated_at": now}),
            rollback=state.current if state else None,
            reason="paired_prospective_validation_passed",
            review=review,
            run=run,
        )
    return review


def monitor(
    db: Session,
    state: Transition,
    window: int,
    rows: list[Pair],
    eligible: int,
    now: datetime,
    registry: Registry,
    run: UUID | None,
) -> Review | None:
    lock(db)
    if state != active(db, state.family, now) or state.current is None:
        return None
    key = f"context-monitor:{state.family}:{state.sequence}:{window}"
    if db.get(ResearchRow, key):
        return None
    looks = (
        db.scalar(
            select(func.count())
            .select_from(ResearchRow)
            .where(
                ResearchRow.kind == DECISION,
                ResearchRow.data["family"].astext == state.family,
                ResearchRow.data["monitor"].astext == "true",
            )
        )
        or 0
    )
    decision = assess(state.family, rows, eligible, looks + 1, monitor=True)
    review = Review(
        cohort=key,
        evaluation=decision,
        population=tuple(sorted(row.fixture for row in rows)),
        cohort_digest=fingerprint(
            [
                (row.fixture, row.actual, row.candidate, row.champion)
                for row in sorted(rows, key=lambda row: row.fixture)
            ]
        ),
        comparator_artifacts=(state.rollback.artifact if state.rollback else INCUMBENT,),
        activation=state.key(),
        monitor=True,
    )
    ResearchStore.put(
        db, key, DECISION, review.model_dump(mode="json") | {"family": state.family}, now
    )
    if decision.status == "rollback":
        fallback(db, state, now, registry, ";".join(decision.reasons), run, review)
    return review


def inventory(db: Session, now: datetime) -> dict[str, object]:
    from agentcore.domains.football.research.context_training import previous_study

    study = previous_study(db)

    def records(kind: str) -> list[Payload]:
        return [
            item.data
            for item in db.scalars(
                select(ResearchRow)
                .where(ResearchRow.kind == kind, ResearchRow.created_at <= now)
                .order_by(ResearchRow.created_at.desc(), ResearchRow.key.desc())
                .limit(30)
            )
        ]

    status: dict[str, object] = {}
    for family in FAMILIES:
        state = active(db, family, now)
        candidate = pending(db, family, now)
        complete = 0
        probes = eligible_frozen = 0
        blockers: dict[str, int] = {}
        if candidate:
            probe = ResearchRow
            comparator = [
                probe.data["champion"][target].astext.is_not(None) for target in TARGETS[family]
            ]
            conditions = (
                probe.kind == SHADOW,
                probe.data["cohort"].astext == candidate.key(),
                probe.created_at <= now,
            )
            probes, complete, eligible_frozen = db.execute(
                select(
                    func.count(),
                    func.count().filter(*comparator),
                    func.count().filter(
                        *comparator, probe.data["promotion_eligible"].astext == "true"
                    ),
                ).where(*conditions)
            ).one()
            blocker = probe.data["blocker"].astext.label("blocker_code")
            blockers = {
                reason: count
                for reason, count in db.execute(
                    select(blocker, func.count())
                    .where(*conditions, blocker.is_not(None))
                    .group_by("blocker_code")
                )
            }
        reason = (
            "waiting_for_frozen_forecasts"
            if candidate and not probes
            else "incomplete_active_comparator"
            if probes and not complete
            else "no_eligible_durable_input"
            if probes and not eligible_frozen
            else "independent_results_pending"
            if candidate
            else "no_eligible_candidate"
        )
        status[family] = {
            "active": state.current.model_dump(mode="json") if state and state.current else None,
            "previous": state.rollback.model_dump(mode="json")
            if state and state.rollback
            else None,
            "candidate": candidate.model_dump(mode="json") if candidate else None,
            "frozen": probes,
            "eligible_frozen": eligible_frozen,
            "reason": reason,
            "identified_blockers": blockers,
        }
    return {
        "paused": stopped(db, now),
        "families": status,
        "history": records(TRANSITION),
        "decisions": records(DECISION),
        "learning": records(PROGRESS),
        "study": study.data if study else None,
        "method_studies": [item for item in records(STUDY) if item.get("recipe")],
        "count_studies": records("durable_count_study")[:1],
        "version": VERSION,
    }
