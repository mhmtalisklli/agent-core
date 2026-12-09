"""Opt-in budget accounting. No live paid provider is registered by AgentCore."""

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, Decimal
from json import dumps
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field
from sqlalchemy import select, text
from sqlalchemy.orm import Session, sessionmaker

from agentcore.contracts import Contract, Payload
from agentcore.platform.events import EventKind, record
from agentcore.platform.models import PlatformEventRow
from agentcore.providers.efficiency import digest

STOP = "premium:emergency-stop"
CENT_PRECISION = Decimal("0.000001")
MILLION = Decimal(1_000_000)


class Limits(Contract):
    total: Decimal = Field(default=Decimal("10"), gt=0)
    daily: Decimal = Field(default=Decimal("1"), gt=0)
    task: Decimal = Field(default=Decimal("0.10"), gt=0)


class Authorization(Contract):
    experiment: str = Field(min_length=1, max_length=64)
    expires_at: AwareDatetime
    provider_models: frozenset[tuple[str, str]] = Field(min_length=1)
    limits: Limits = Field(default_factory=Limits)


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
    kind: Literal["unexplained_forecast_error", "statistical_investigation", "independent_review"]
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
    return list(db.scalars(query))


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
                row.data = row.data | {"state": "cancelled", "reason": "emergency_stop"}


def public_status(db: Session, now: datetime) -> Payload:
    limits = Limits()
    all_rows = financial_rows(db, "reservation")
    today = [row for row in all_rows if row.data["day"] == now.date().isoformat()]
    paid, reserved = cost_totals(all_rows)
    daily_paid, daily_reserved = cost_totals(today)
    rejected: dict[str, int] = {}
    for row in financial_rows(db, "rejection"):
        reason = str(row.data["reason"])
        rejected[reason] = rejected.get(reason, 0) + 1
    return {
        "mode": "FREE_ONLY",
        "premium_enabled": False,
        "emergency_stop": db.get(PlatformEventRow, STOP) is not None,
        "limits": limits.model_dump(mode="json"),
        "day_utc": now.date().isoformat(),
        "actual_usd": str(paid),
        "reserved_usd": str(reserved),
        "remaining_usd": str(max(Decimal(0), limits.total - paid - reserved)),
        "daily_remaining_usd": str(max(Decimal(0), limits.daily - daily_paid - daily_reserved)),
        "rejected": {key: value for key, value in rejected.items()},
    }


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
                if equivalent_result:
                    raise BudgetRejected("reusable_result")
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
                        row.data = row.data | {
                            "state": "cancelled",
                            "reason": "expired_before_dispatch",
                        }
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
                for name, limit, population in (
                    (
                        "task",
                        auth.limits.task,
                        [row for row in rows if row.data["task"] == request.task],
                    ),
                    ("daily", auth.limits.daily, [row for row in rows if row.data["day"] == day]),
                    ("total", auth.limits.total, rows),
                ):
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
            row = db.get(PlatformEventRow, key)
            if db.get(PlatformEventRow, STOP):
                raise BudgetRejected("emergency_stop")
            if not (
                row and auth and auth.expires_at > now and row.data["experiment"] == auth.experiment
            ):
                raise BudgetRejected("premium_disabled")
            verified_at = datetime.fromisoformat(str(row.data["pricing_verified_at"]))
            if not now - timedelta(hours=24) <= verified_at <= now:
                raise BudgetRejected("pricing_stale")
            if (
                row.data["state"] != "reserved"
                or row.data["day"] != now.astimezone(UTC).date().isoformat()
                or row.created_at <= now - timedelta(minutes=2)
            ):
                raise BudgetRejected("invalid_reservation")
            row.data = row.data | {"state": "dispatched", "dispatched_at": now.isoformat()}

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
            row = db.get(PlatformEventRow, key)
            if not row or row.data["state"] != "dispatched":
                return
            if actual_usd is None or not actual_usd.is_finite() or actual_usd < 0:
                row.data = row.data | {"receipt": "cost_unconfirmed"}
                return
            row.data = row.data | {
                "actual_usd": str(actual_usd),
                "state": "validated" if valid else "reconciled",
                "receipt": "provider_reported",
                "usage": usage or {},
            }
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
