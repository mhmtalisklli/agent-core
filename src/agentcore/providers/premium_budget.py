"""Durable opt-in accounting for isolated premium research."""

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, Decimal
from json import dumps
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, model_validator
from sqlalchemy import select, text
from sqlalchemy.orm import Session, sessionmaker

from agentcore.contracts import Contract, Payload
from agentcore.platform.events import EventKind, record
from agentcore.platform.models import PlatformEventRow
from agentcore.providers.efficiency import digest

STOP = "premium:emergency-stop"
CENT_PRECISION = Decimal("0.000001")
MILLION = Decimal(1_000_000)
TRANSFER_EXPERIMENT = "owner-directive-019"
CONTINUATION_EXPERIMENT = "owner-directive-019-2"
ON_DEMAND_EXPERIMENT = "owner-approved-conditional-review"
STANDING_EXPERIMENT = "task-024-standing-statistical-review"
STANDING_LIMITS = (Decimal("4"), Decimal("0.50"), Decimal("0.15"))
STANDING_DURATION = timedelta(days=14)
STANDING_CHANGES = ("claim", "unconfirmed", "receipt", "cancel")
type PremiumMode = Literal["FREE_ONLY", "FREE_FIRST"]
REDESIGN_EXPERIMENT = "owner-directive-021"
RECONSTRUCTION_EXPERIMENT = "task-022-intelligence-reconstruction"
DEEP_TEACHER_EXPERIMENT = "task-022-1-deep-teacher-learning"
DEEP_TEACHER_ORDERS = (
    "goals-method",
    "counts-method",
    "context-method",
    "goals-feedback",
    "counts-feedback",
    "context-feedback",
    "calibration-review",
    "lifecycle-review",
    "independent-review",
)
DEEP_TEACHER_CAP = Decimal("9")
DEEP_TEACHER_TASKS = frozenset(f"task-022-1-{name}" for name in DEEP_TEACHER_ORDERS)
RECONSTRUCTION_TASKS = frozenset(
    f"task-022-{name}" for name in ("architecture", "statistics", "independent")
)
REDESIGN_TASKS = frozenset(
    f"task-021-{name}" for name in ("architecture", "statistics", "independent")
)
CONTINUATION_CAP = Decimal("2")
CONTINUATION_TASKS = frozenset(
    f"task-019-2-{name}" for name in ("counts", "competition", "players", "rolling", "independent")
)
type Track = Literal["architecture", "statistics", "independent"]
TRANSFER_CEILINGS: dict[Track, Decimal] = {
    "architecture": Decimal("3"),
    "statistics": Decimal("2"),
    "independent": Decimal("1"),
}
TRANSFER_SPENDABLE = sum(TRANSFER_CEILINGS.values(), Decimal(0))
TRANSFER_RESERVE = Decimal("4")


class Limits(Contract):
    total: Decimal = Field(default=Decimal("10"), gt=0)
    daily: Decimal = Field(default=Decimal("1"), gt=0)
    task: Decimal = Field(default=Decimal("0.10"), gt=0)


class Authorization(Contract):
    experiment: str = Field(min_length=1, max_length=64)
    expires_at: AwareDatetime
    provider_models: frozenset[tuple[str, str]] = Field(min_length=1)
    limits: Limits = Field(default_factory=Limits)
    tracks: dict[Track, Decimal] = Field(default_factory=dict)
    task_caps: dict[str, Decimal] = Field(default_factory=dict)
    task_models: dict[str, tuple[str, str]] = Field(default_factory=dict)
    approval: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def validate_limits(self) -> "Authorization":
        if (self.experiment in {ON_DEMAND_EXPERIMENT, STANDING_EXPERIMENT}) != (
            self.approval is not None
        ):
            raise ValueError("Conditional review requires its local approval fingerprint")
        if self.experiment == STANDING_EXPERIMENT and (
            (self.limits.total, self.limits.daily, self.limits.task) != STANDING_LIMITS
            or self.tracks
            or self.task_caps
            or self.task_models
            or len(self.provider_models) != 1
            or any(provider != "openrouter-premium" for provider, _ in self.provider_models)
        ):
            raise ValueError("Invalid standing research limits")
        bounded_tasks = {
            REDESIGN_EXPERIMENT: REDESIGN_TASKS,
            RECONSTRUCTION_EXPERIMENT: RECONSTRUCTION_TASKS,
            DEEP_TEACHER_EXPERIMENT: DEEP_TEACHER_TASKS,
        }.get(self.experiment)
        if bounded_tasks is not None:
            if (
                self.tracks
                or self.task_caps.keys() != bounded_tasks
                or self.task_models.keys() != bounded_tasks
                or not set(self.task_models.values()) <= self.provider_models
                or not all(Decimal(0) < cap <= self.limits.task for cap in self.task_caps.values())
                or self.limits.total > sum(self.task_caps.values())
                or (
                    self.experiment == DEEP_TEACHER_EXPERIMENT
                    and (
                        self.limits.total > DEEP_TEACHER_CAP or self.limits.daily > DEEP_TEACHER_CAP
                    )
                )
            ):
                raise ValueError("Invalid redesign budget profile")
            return self
        if self.experiment == CONTINUATION_EXPERIMENT:
            if (
                self.tracks
                or self.task_caps.keys() != CONTINUATION_TASKS
                or self.task_models.keys() != CONTINUATION_TASKS
                or not set(self.task_models.values()) <= self.provider_models
                or self.limits.total > CONTINUATION_CAP
                or self.limits.daily > min(Decimal("1"), self.limits.total)
                or any(
                    not Decimal(0) < value <= self.limits.task for value in self.task_caps.values()
                )
            ):
                raise ValueError("Invalid continuation budget profile")
            return self
        if self.task_models:
            raise ValueError("Explicit task routing is reserved for the continuation")
        if not self.tracks:
            if self.experiment == TRANSFER_EXPERIMENT or self.task_caps:
                raise ValueError("Transfer authorization requires the reviewed tracks")
            return self
        if (
            self.experiment != TRANSFER_EXPERIMENT
            or self.tracks.keys() != TRANSFER_CEILINGS.keys()
            or any(
                not Decimal(0) < limit <= TRANSFER_CEILINGS[track]
                for track, limit in self.tracks.items()
            )
            or self.limits.total > sum(self.tracks.values())
            or self.limits.daily > self.limits.total
            or any(not Decimal(0) < cap <= self.limits.task for cap in self.task_caps.values())
        ):
            raise ValueError("Invalid one-time budget profile")
        return self


class Pricing(Contract):
    provider: str = Field(min_length=1, max_length=64)
    model: str = Field(min_length=1, max_length=128)
    verified_at: AwareDatetime
    source: str = Field(min_length=1, max_length=400)
    input_per_million: Decimal = Field(ge=0)
    output_per_million: Decimal = Field(ge=0)
    reasoning_per_million: Decimal = Field(ge=0)
    request_fee: Decimal = Field(ge=0)
    surcharge: Decimal = Field(ge=0)
    hard_limits_verified: Literal[True]


class PremiumResearch(Contract):
    task: str = Field(min_length=1, max_length=100)
    agent: str = Field(min_length=1, max_length=64)
    kind: Literal[
        "unexplained_forecast_error",
        "statistical_investigation",
        "independent_review",
        "architecture_review",
    ]
    track: Track | None = None
    objective: str = Field(min_length=1, max_length=600)
    evidence: Payload = Field(min_length=1)
    deliverable: str = Field(min_length=1, max_length=400)
    schema_: Payload = Field(min_length=1)
    justification: str = Field(min_length=1, max_length=400)
    provider: str = Field(min_length=1, max_length=64)
    model: str = Field(min_length=1, max_length=128)
    output_cap: int = Field(gt=0, le=8_192)
    reasoning_cap: int = Field(ge=0, le=32_768)
    externally_permitted: Literal[True]


class Quote(Contract):
    maximum_usd: Decimal
    estimated_input: int


class BudgetRejected(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def quote(request: PremiumResearch, pricing: Pricing, now: datetime) -> Quote:
    if (pricing.provider, pricing.model) != (request.provider, request.model):
        raise BudgetRejected("pricing_model_mismatch")
    if not now - timedelta(hours=24) <= pricing.verified_at <= now:
        raise BudgetRejected("pricing_stale")
    # Bound the complete UTF-8 JSON request, allowing for provider framing and instructions.
    size = len(dumps(request.model_dump(mode="json"), ensure_ascii=True).encode()) + 1024
    maximum = (
        pricing.input_per_million * size
        + pricing.output_per_million * request.output_cap
        + pricing.reasoning_per_million * request.reasoning_cap
    ) / MILLION
    maximum = (maximum + pricing.request_fee) * (1 + pricing.surcharge)
    if maximum <= 0:
        raise BudgetRejected("use_free_route")
    return Quote(
        maximum_usd=maximum.quantize(CENT_PRECISION, rounding=ROUND_CEILING), estimated_input=size
    )


def lock(db: Session) -> None:
    db.execute(text("SELECT pg_advisory_xact_lock(913790482)"))


def financial_rows(
    db: Session, entry: str, experiment: str | None = None
) -> list[PlatformEventRow]:
    query = select(PlatformEventRow).where(
        PlatformEventRow.kind == EventKind.PREMIUM,
        PlatformEventRow.data["entry"].astext == entry,
    )
    if experiment is not None:
        query = query.where(PlatformEventRow.data["experiment"].astext == experiment)
    rows = list(db.scalars(query))
    if entry != "reservation":
        return rows
    standing_keys = [
        f"{row.key}:{change}"
        for row in rows
        if row.data.get("experiment") == STANDING_EXPERIMENT
        for change in STANDING_CHANGES
    ]
    updates = (
        {
            row.key: row
            for row in db.scalars(
                select(PlatformEventRow).where(PlatformEventRow.key.in_(standing_keys))
            )
        }
        if standing_keys
        else {}
    )
    return [effective(row, updates) for row in rows]


def effective(row: PlatformEventRow, updates: dict[str, PlatformEventRow]) -> PlatformEventRow:
    if row.data.get("experiment") != STANDING_EXPERIMENT:
        return row
    data = dict(row.data)
    for change in STANDING_CHANGES:
        if (item := updates.get(f"{row.key}:{change}")) and item.kind == EventKind.PREMIUM:
            data.update(item.data)
    return PlatformEventRow(
        key=row.key,
        kind=row.kind,
        source=row.source,
        created_at=row.created_at,
        notify=row.notify,
        data=data,
    )


def reservation(db: Session, key: str) -> PlatformEventRow | None:
    row = db.get(PlatformEventRow, key)
    if row and row.data.get("experiment") == STANDING_EXPERIMENT:
        changes = {
            item.key: item
            for change in STANDING_CHANGES
            if (item := db.get(PlatformEventRow, f"{key}:{change}"))
        }
        return effective(row, changes)
    return row


def change_reservation(
    db: Session, row: PlatformEventRow, change: str, data: Payload, now: datetime
) -> None:
    if row.data.get("experiment") == STANDING_EXPERIMENT:
        record(db, f"{row.key}:{change}", EventKind.PREMIUM, row.source, now, data)
    else:
        row.data = row.data | data


def cost_totals(rows: list[PlatformEventRow]) -> tuple[Decimal, Decimal]:
    spent = sum(
        (
            Decimal(str(row.data["actual_usd"]))
            for row in rows
            if row.data.get("actual_usd") is not None
        ),
        Decimal(0),
    )
    held = sum(
        (
            Decimal(str(row.data["maximum_usd"]))
            for row in rows
            if row.data.get("state") in {"reserved", "dispatched"}
        ),
        Decimal(0),
    )
    return spent, held


def kill(sessions: sessionmaker[Session], actor: str) -> None:
    with sessions.begin() as db:
        lock(db)
        record(
            db,
            STOP,
            EventKind.PREMIUM,
            "local-operator",
            datetime.now(UTC),
            {"entry": "kill", "actor": actor},
        )
        for row in financial_rows(db, "reservation"):
            if row.data.get("state") == "reserved":
                change_reservation(
                    db,
                    row,
                    "cancel",
                    {"state": "cancelled", "reason": "emergency_stop"},
                    datetime.now(UTC),
                )


def continuation_status(db: Session, now: datetime, stopped: bool) -> Payload | None:
    rows = list(
        db.scalars(
            select(PlatformEventRow)
            .where(
                PlatformEventRow.kind == EventKind.PREMIUM,
                PlatformEventRow.data["experiment"].astext == CONTINUATION_EXPERIMENT,
            )
            .order_by(PlatformEventRow.created_at)
        )
    )
    entries = {entry: row.data for row in rows if isinstance(entry := row.data.get("entry"), str)}
    grant = entries.get("continuation_grant")
    if grant is None:
        return None
    spent, outstanding = cost_totals([row for row in rows if row.data["entry"] == "reservation"])
    reviews: Payload = {
        str(row.data["scope"]): "recovered" if row.data.get("recovered_from") else "validated"
        for row in rows
        if row.data["entry"] == "continuation_result"
    }
    state = (
        "closed"
        if "continuation_closed" in entries
        else "stopped"
        if stopped
        else "expired"
        if datetime.fromisoformat(str(grant["expires_at"])) <= now
        else "authorized"
    )
    return {
        "state": state,
        "spent_usd": str(spent),
        "reserved_usd": str(outstanding),
        "protected_reserve_usd": str(TRANSFER_RESERVE),
        "reviews": reviews,
        "baseline": entries.get("transfer_baseline", {}).get("summary"),
        "comparison": entries.get("transfer_comparison", {}).get("summary"),
        "application": entries.get("transfer_application", {}).get("summary"),
    }


def premium_mode(db: Session) -> PremiumMode:
    mode = db.scalar(
        select(PlatformEventRow.data["mode"].astext)
        .where(
            PlatformEventRow.kind == EventKind.PREMIUM,
            PlatformEventRow.data["entry"].astext == "routing_policy",
        )
        .order_by(PlatformEventRow.created_at.desc(), PlatformEventRow.key.desc())
        .limit(1)
    )
    return "FREE_FIRST" if mode == "FREE_FIRST" else "FREE_ONLY"


def set_premium_mode(db: Session, mode: PremiumMode) -> bool:
    lock(db)
    if premium_mode(db) == mode:
        return False
    record(
        db,
        f"premium:policy:{uuid4()}",
        EventKind.PREMIUM,
        "local-operator",
        datetime.now(UTC),
        {"entry": "routing_policy", "mode": mode},
    )
    return True


def public_status(db: Session, now: datetime) -> Payload:
    from agentcore.platform.standing_review import status as standing_status

    limits = Limits()
    all_rows = financial_rows(db, "reservation")
    today = [row for row in all_rows if row.data["day"] == now.date().isoformat()]
    paid, reserved = cost_totals(all_rows)
    daily_paid, daily_reserved = cost_totals(today)
    rejected: dict[str, int] = {}
    for row in financial_rows(db, "rejection"):
        reason = str(row.data["reason"])
        rejected[reason] = rejected.get(reason, 0) + 1
    stopped = db.get(PlatformEventRow, STOP) is not None
    grants = financial_rows(db, "transfer_grant", TRANSFER_EXPERIMENT)
    grant = max(grants, key=lambda row: row.created_at, default=None)
    plan_rows = financial_rows(db, "transfer_plan", TRANSFER_EXPERIMENT)
    if grant:
        plan_rows = [
            row
            for row in plan_rows
            if isinstance(outline := row.data.get("outline"), dict)
            and outline.get("plan") == grant.data.get("plan")
        ]
    plan = max(plan_rows, key=lambda row: row.created_at, default=None)
    scope = [row for row in all_rows if row.data["experiment"] == TRANSFER_EXPERIMENT]
    terminal_tracks = {
        track
        for row in scope
        if isinstance(track := row.data.get("track"), str)
        and track in TRANSFER_CEILINGS
        and row.data.get("state") in {"validated", "reconciled"}
    }
    settled = len(terminal_tracks) == len(TRANSFER_CEILINGS)
    active = bool(
        grant
        and not stopped
        and not settled
        and datetime.fromisoformat(str(grant.data["expires_at"])) > now
    )
    results = {
        row.data["track"]: row.data
        for row in financial_rows(db, "transfer_result", TRANSFER_EXPERIMENT)
    }
    tracks: Payload = {}
    for track, ceiling in TRANSFER_CEILINGS.items():
        orders = [row for row in scope if row.data.get("track") == track]
        spent, outstanding = cost_totals(orders)
        result = results.get(track, {})
        review = result.get("review")
        findings = review.get("findings") if isinstance(review, dict) else None
        tracks[track] = {
            "ceiling_usd": str(ceiling),
            "spent_usd": str(spent),
            "reserved_usd": str(outstanding),
            "status": (
                "validated_review"
                if findings
                else "invalid_review"
                if track in terminal_tracks
                else "awaiting_receipt"
                if outstanding
                else "ready_for_manual_run"
                if active
                else "awaiting_authorization"
            ),
            "findings": len(findings) if isinstance(findings, list) else 0,
            "recommendations": [
                {"title": item.get("title"), "status": item.get("status")}
                for item in findings
                if isinstance(item, dict)
            ]
            if isinstance(findings, list)
            else [],
        }

    def latest(entry: str) -> PlatformEventRow | None:
        return max(
            financial_rows(db, entry, TRANSFER_EXPERIMENT),
            key=lambda row: row.created_at,
            default=None,
        )

    baseline = latest("transfer_baseline")
    comparison = latest("transfer_comparison")
    application = latest("transfer_application")
    transfer: Payload = {
        "plan": plan.data["outline"] if plan else None,
        "baseline": baseline.data["summary"] if baseline else None,
        "comparison": comparison.data["summary"] if comparison else None,
        "application": application.data["summary"] if application else None,
        "objectives": plan.data["objectives"] if plan else {},
        "authorized": active,
        "settled": settled,
        "expires_at": grant.data["expires_at"] if grant else None,
        "protected_reserve_usd": str(TRANSFER_RESERVE),
        "tracks": tracks,
    }
    return {
        "mode": premium_mode(db),
        "ordinary_route": "FREE_ONLY",
        "premium_enabled": active,
        "emergency_stop": stopped,
        "transfer": transfer,
        "continuation": continuation_status(db, now, stopped),
        "standing_review": standing_status(db, now),
        "limits": limits.model_dump(mode="json"),
        "day_utc": now.date().isoformat(),
        "actual_usd": str(paid),
        "reserved_usd": str(reserved),
        "remaining_usd": str(max(Decimal(0), limits.total - paid - reserved)),
        "daily_remaining_usd": str(max(Decimal(0), limits.daily - daily_paid - daily_reserved)),
        "rejected": {key: value for key, value in rejected.items()},
    }


def require_conditional_grant(
    db: Session,
    auth: Authorization,
    task: str,
    model: str,
    now: datetime,
) -> None:
    if auth.experiment != ON_DEMAND_EXPERIMENT:
        return
    if premium_mode(db) != "FREE_FIRST":
        raise BudgetRejected("conditional_premium_disabled")
    grant = db.get(PlatformEventRow, f"premium:conditional-grant:{auth.approval}")
    if (
        not grant
        or grant.kind != EventKind.PREMIUM
        or grant.data.get("entry") != "conditional_grant"
        or grant.data.get("experiment") != auth.experiment
        or grant.created_at > now
        or grant.data.get("task") != task
        or grant.data.get("model") != model
        or grant.data.get("expires_at") != auth.expires_at.isoformat()
        or grant.data.get("maximum_usd") != str(auth.limits.task)
    ):
        raise BudgetRejected("conditional_review_not_authorized")


def require_standing_grant(db: Session, auth: Authorization, model: str, now: datetime) -> None:
    if auth.experiment != STANDING_EXPERIMENT:
        return
    grant = db.get(PlatformEventRow, f"premium:standing-grant:{auth.approval}")
    if (
        premium_mode(db) != "FREE_FIRST"
        or not grant
        or grant.kind != EventKind.PREMIUM
        or grant.source != "local-operator"
        or grant.data.get("entry") != "standing_grant"
        or grant.data.get("experiment") != STANDING_EXPERIMENT
        or not grant.created_at <= now < auth.expires_at
        or auth.expires_at != grant.created_at + STANDING_DURATION
        or grant.data.get("expires_at") != auth.expires_at.isoformat()
        or grant.data.get("model") != model
    ):
        raise BudgetRejected("standing_review_not_authorized")


class PremiumLedger:
    def __init__(self, sessions: sessionmaker[Session], authorization: Authorization | None = None):
        self.sessions = sessions
        self.authorization = authorization

    def reserve(
        self,
        request: PremiumResearch,
        pricing: Pricing | None,
        *,
        equivalent_result: bool,
        now: datetime,
    ) -> str:
        auth = self.authorization
        reason = None
        key = ""
        with self.sessions.begin() as db:
            lock(db)
            try:
                if db.get(PlatformEventRow, STOP):
                    raise BudgetRejected("emergency_stop")
                if not auth or auth.expires_at <= now:
                    raise BudgetRejected("premium_disabled")
                if (request.provider, request.model) not in auth.provider_models:
                    raise BudgetRejected("model_not_authorized")
                on_demand = auth.experiment == ON_DEMAND_EXPERIMENT
                standing = auth.experiment == STANDING_EXPERIMENT
                require_standing_grant(db, auth, request.model, now)
                if standing and (
                    request.agent != "football_research"
                    or request.kind != "statistical_investigation"
                    or not request.task.startswith("standing-review-")
                ):
                    raise BudgetRejected("out_of_scope")
                require_conditional_grant(db, auth, request.task, request.model, now)
                if equivalent_result:
                    raise BudgetRejected("reusable_result")
                if (request.track is None) != (not auth.tracks):
                    raise BudgetRejected("out_of_scope")
                if auth.tracks and (
                    request.track not in auth.tracks or request.task not in auth.task_caps
                ):
                    raise BudgetRejected("out_of_scope")
                continued = auth.experiment in (
                    CONTINUATION_EXPERIMENT,
                    REDESIGN_EXPERIMENT,
                    RECONSTRUCTION_EXPERIMENT,
                    DEEP_TEACHER_EXPERIMENT,
                )
                if continued and auth.task_models.get(request.task) != (
                    request.provider,
                    request.model,
                ):
                    raise BudgetRejected("out_of_scope")
                if pricing is None:
                    raise BudgetRejected("unknown_pricing")
                bound = quote(request, pricing, now)
                signal = digest(
                    [
                        request.kind,
                        request.objective,
                        request.evidence,
                        request.deliverable,
                        request.schema_,
                    ]
                )
                rows = financial_rows(db, "reservation", auth.experiment)
                for row in rows:
                    if row.data["state"] == "reserved" and row.created_at <= now - timedelta(
                        minutes=2
                    ):
                        data: Payload = {"state": "cancelled", "reason": "expired_before_dispatch"}
                        change_reservation(db, row, "cancel", data, now)
                        if standing:
                            row.data = row.data | data
                all_rows = financial_rows(db, "reservation")
                if any(
                    (
                        row.data["state"] == "dispatched"
                        or row.data["state"] == "reserved"
                        and (row.created_at > now - timedelta(minutes=2))
                    )
                    and (standing or row.data.get("experiment") == STANDING_EXPERIMENT)
                    for row in all_rows
                ):
                    raise BudgetRejected("unreconciled_premium_request")
                if any(
                    row.data["objective"] == signal
                    and row.data["state"]
                    in {
                        "dispatched",
                        "reserved",
                        "validated",
                    }
                    for row in rows
                ):
                    raise BudgetRejected("duplicate_objective")
                day = now.astimezone(UTC).date().isoformat()
                task_rows = [row for row in rows if row.data["task"] == request.task]
                if (auth.tracks or continued or on_demand or standing) and any(
                    row.data["state"] != "cancelled" for row in task_rows
                ):
                    raise BudgetRejected("work_order_already_attempted")
                daily_rows = all_rows if continued or on_demand else rows
                if on_demand and any(row.data["state"] == "dispatched" for row in daily_rows):
                    raise BudgetRejected("unreconciled_premium_request")
                by_scope = [
                    (
                        "task",
                        auth.task_caps.get(request.task, auth.limits.task),
                        task_rows,
                    ),
                    (
                        "daily",
                        auth.limits.daily,
                        [row for row in daily_rows if row.data["day"] == day],
                    ),
                    ("total", auth.limits.total, daily_rows if on_demand else rows),
                ]
                if request.track is not None:
                    by_scope.append(
                        (
                            "track",
                            auth.tracks[request.track],
                            [row for row in rows if row.data.get("track") == request.track],
                        )
                    )
                for name, limit, population in by_scope:
                    if sum(cost_totals(population)) + bound.maximum_usd > limit:
                        raise BudgetRejected(f"{name}_budget")
                key = f"premium:reservation:{uuid4()}"
                record(
                    db,
                    key,
                    EventKind.PREMIUM,
                    request.provider,
                    now,
                    {
                        "entry": "reservation",
                        "state": "reserved",
                        "experiment": auth.experiment,
                        "task": request.task,
                        "track": request.track,
                        "day": day,
                        "agent": request.agent,
                        "model": request.model,
                        "objective": signal,
                        "kind": request.kind,
                        "maximum_usd": str(bound.maximum_usd),
                        "estimated_input": bound.estimated_input,
                        "output_cap": request.output_cap,
                        "reasoning_cap": request.reasoning_cap,
                        "pricing_verified_at": pricing.verified_at.isoformat(),
                        "approval": auth.approval,
                        "actual_usd": None,
                    },
                )
            except BudgetRejected as error:
                reason = error.reason
                record(
                    db,
                    f"premium:rejection:{uuid4()}",
                    EventKind.PREMIUM,
                    request.provider,
                    now,
                    {
                        "entry": "rejection",
                        "reason": reason,
                        "model": request.model,
                        "agent": request.agent,
                        "kind": request.kind,
                    },
                )
        if reason:
            raise BudgetRejected(reason)
        return key

    def claim(self, key: str, now: datetime) -> None:
        with self.sessions.begin() as db:
            lock(db)
            auth = self.authorization
            row = reservation(db, key)
            if db.get(PlatformEventRow, STOP):
                raise BudgetRejected("emergency_stop")
            if not (
                row and auth and auth.expires_at > now and row.data["experiment"] == auth.experiment
            ):
                raise BudgetRejected("premium_disabled")
            if auth.experiment == ON_DEMAND_EXPERIMENT:
                if row.data.get("approval") != auth.approval:
                    raise BudgetRejected("conditional_review_not_authorized")
                require_conditional_grant(
                    db,
                    auth,
                    str(row.data["task"]),
                    str(row.data["model"]),
                    now,
                )
            if auth.experiment == STANDING_EXPERIMENT:
                if row.data.get("approval") != auth.approval:
                    raise BudgetRejected("standing_review_not_authorized")
                require_standing_grant(db, auth, str(row.data["model"]), now)
            verified_at = datetime.fromisoformat(str(row.data["pricing_verified_at"]))
            if not now - timedelta(hours=24) <= verified_at <= now:
                raise BudgetRejected("pricing_stale")
            if (
                row.data["state"] != "reserved"
                or row.data["day"] != now.astimezone(UTC).date().isoformat()
                or row.created_at <= now - timedelta(minutes=2)
            ):
                raise BudgetRejected("invalid_reservation")
            change_reservation(
                db, row, "claim", {"state": "dispatched", "dispatched_at": now.isoformat()}, now
            )

    def reconcile(
        self,
        key: str,
        actual_usd: Decimal | None,
        *,
        usage: Payload | None = None,
        valid: bool = False,
    ) -> None:
        with self.sessions.begin() as db:
            lock(db)
            self.write_receipt(db, key, actual_usd, usage=usage, valid=valid)

    @staticmethod
    def write_receipt(
        db: Session,
        key: str,
        actual_usd: Decimal | None,
        *,
        usage: Payload | None = None,
        valid: bool = False,
    ) -> None:
        """Write under the ledger lock, optionally in the same commit as a validated result."""
        row = reservation(db, key)
        if not row or row.data["state"] != "dispatched":
            return
        now = datetime.now(UTC)
        if actual_usd is None or not actual_usd.is_finite() or actual_usd < 0:
            data: Payload = {"receipt": "cost_unconfirmed", "usage": usage or {}}
            if row.data.get("experiment") == STANDING_EXPERIMENT:
                record(db, f"{row.key}:unconfirmed", EventKind.PREMIUM, row.source, now, data)
            else:
                row.data = row.data | data
            return
        change_reservation(
            db,
            row,
            "receipt",
            {
                "actual_usd": str(actual_usd),
                "state": "validated" if valid else "reconciled",
                "receipt": "provider_reported",
                "usage": usage or {},
            },
            now,
        )
        if actual_usd > Decimal(str(row.data["maximum_usd"])):
            record(
                db,
                STOP,
                EventKind.PREMIUM,
                "finance",
                datetime.now(UTC),
                {"entry": "kill", "reason": "provider_exceeded_estimate"},
            )

    async def run[T](
        self,
        request: PremiumResearch,
        pricing: Pricing | None,
        dispatch: Callable[[PremiumResearch], Awaitable[tuple[T, Decimal | None, Payload]]],
        *,
        equivalent_result: bool,
    ) -> T:
        """A future authorized adapter supplies a capped dispatch and sanitized usage receipt."""
        key = self.reserve(
            request, pricing, equivalent_result=equivalent_result, now=datetime.now(UTC)
        )
        self.claim(key, datetime.now(UTC))
        try:
            result, actual, usage = await dispatch(request)
        except BaseException:
            self.reconcile(key, None)
            raise
        self.reconcile(key, actual, usage=usage, valid=True)
        return result
