"""One locally authorized, bounded expert-review grant shared by scheduled research."""

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from pydantic import AwareDatetime, SecretStr, ValidationError
from sqlalchemy.orm import Session, sessionmaker

from agentcore.contracts import Contract, Payload
from agentcore.platform.events import EventKind, record
from agentcore.platform.models import PlatformEventRow
from agentcore.platform.on_demand_review import ReviewJob, bind_key, reviewed
from agentcore.providers.efficiency import circuit_open_until, digest
from agentcore.providers.openrouter_premium import (
    PROVIDER,
    KeyStatus,
    OpenRouterPremium,
    Receipt,
    Route,
    parse_route,
    wire,
)
from agentcore.providers.premium_budget import (
    STANDING_DURATION,
    STANDING_EXPERIMENT,
    STANDING_LIMITS,
    STOP,
    Authorization,
    BudgetRejected,
    Limits,
    PremiumLedger,
    cost_totals,
    financial_rows,
    lock,
    premium_mode,
    quote,
)

MODEL = "openai/gpt-6.2-sol"
ENDPOINT = "openai"
GRANT = "standing_grant"
RESULT = "standing_review_result"
LIMITS = Limits(total=STANDING_LIMITS[0], daily=STANDING_LIMITS[1], task=STANDING_LIMITS[2])


class Plan(Contract):
    route: Route
    reviewed_at: AwareDatetime
    key_binding: str
    provider_limit: Decimal

    def fingerprint(self) -> str:
        return digest(
            [
                STANDING_EXPERIMENT,
                LIMITS.model_dump(mode="json"),
                STANDING_DURATION.days,
                self.model_dump(mode="json"),
            ]
        )

    def outline(self) -> Payload:
        return {
            "plan": self.fingerprint(),
            "purpose": "Scheduled football methodology reviews after verified free-review failures",
            "data": "Only generic, locally constructed statistical methodology packets",
            "limits_usd": LIMITS.model_dump(mode="json"),
            "duration_days_from_approval": STANDING_DURATION.days,
            "provider_key_limit_usd": str(self.provider_limit),
            "model": self.route.model,
            "endpoint": self.route.tag,
            "revision": self.route.revision,
            "pricing": self.route.pricing().model_dump(mode="json"),
            "safety_retention": self.route.safety_retention,
        }


def grant_row(db: Session) -> PlatformEventRow | None:
    return max(
        financial_rows(db, GRANT, STANDING_EXPERIMENT),
        key=lambda row: row.created_at,
        default=None,
    )


def status(db: Session, now: datetime) -> Payload:
    grant = grant_row(db)
    rows = financial_rows(db, "reservation", STANDING_EXPERIMENT)
    spent, held = cost_totals(rows)
    today = now.astimezone(UTC).date().isoformat()
    daily = sum(cost_totals([row for row in rows if row.data["day"] == today]))
    return {
        "state": (
            "awaiting_local_authorization"
            if not grant
            else "stopped"
            if db.get(PlatformEventRow, STOP) is not None or premium_mode(db) != "FREE_FIRST"
            else "expired"
            if grant.created_at + STANDING_DURATION <= now
            else "authorized"
        ),
        "spent_usd": str(spent),
        "held_usd": str(held),
        "remaining_usd": str(max(Decimal(0), LIMITS.total - spent - held)),
        "daily_remaining_usd": str(max(Decimal(0), LIMITS.daily - daily)),
        "expires_at": grant.data["expires_at"] if grant else None,
        "completed_reviews": len(financial_rows(db, RESULT, STANDING_EXPERIMENT)),
    }


def account_check(db: Session, account: KeyStatus, balance: Decimal, needed: Decimal) -> None:
    account.require_transfer_cap(needed)
    if balance < needed:
        raise BudgetRejected("openrouter_balance_too_low")
    rows = financial_rows(db, "reservation")
    if any(row.data.get("state") == "dispatched" for row in rows):
        raise BudgetRejected("unreconciled_premium_request")
    paid, _ = cost_totals(rows)
    if account.usage_usd is None or abs(account.usage_usd - paid) > Decimal(".000001"):
        raise BudgetRejected("unattributed_openrouter_usage")


class StandingReview:
    def __init__(self, sessions: sessionmaker[Session], adapter: OpenRouterPremium) -> None:
        self.sessions, self.adapter = sessions, adapter

    async def metadata(
        self, credential: SecretStr, *, model: str = MODEL, endpoint: str = ENDPOINT
    ) -> tuple[Route, KeyStatus, Decimal]:
        catalog, key, balance = await asyncio.gather(
            self.adapter.zdr_catalog(),
            self.adapter.key_status(credential),
            self.adapter.credit_balance(credential),
        )
        return parse_route(catalog, model, endpoint, datetime.now(UTC)), key, balance

    async def prepare(self) -> Plan:
        credential = self.adapter.credential()
        route, key, balance = await self.metadata(credential)
        with self.sessions() as db:
            if db.get(PlatformEventRow, STOP) is not None or premium_mode(db) != "FREE_FIRST":
                raise BudgetRejected("standing_review_disabled")
            if grant_row(db):
                raise BudgetRejected("standing_grant_already_recorded")
            account_check(db, key, balance, LIMITS.total)
        assert key.limit_usd is not None  # Checked by the provider cap validation.
        return Plan(
            route=route,
            reviewed_at=datetime.now(UTC),
            provider_limit=key.limit_usd,
            key_binding=bind_key(credential.get_secret_value()),
        )

    async def authorize(self, original: Plan) -> datetime:
        fresh = await self.prepare()
        now = datetime.now(UTC)
        if (
            now - original.reviewed_at > timedelta(days=1)
            or fresh.key_binding != original.key_binding
            or fresh.provider_limit != original.provider_limit
            or not fresh.route.within(original.route)
        ):
            raise BudgetRejected("standing_plan_changed_or_expired")
        expires = now + STANDING_DURATION
        with self.sessions.begin() as db:
            lock(db)
            if db.get(PlatformEventRow, STOP) is not None or premium_mode(db) != "FREE_FIRST":
                raise BudgetRejected("standing_review_disabled")
            if grant_row(db):
                raise BudgetRejected("standing_grant_already_recorded")
            record(
                db,
                f"premium:standing-grant:{original.fingerprint()}",
                EventKind.PREMIUM,
                "local-operator",
                now,
                {
                    "entry": GRANT,
                    "experiment": STANDING_EXPERIMENT,
                    "expires_at": expires.isoformat(),
                    "model": original.route.model,
                    "plan": original.model_dump(mode="json"),
                },
            )
        return expires

    async def run(self, job: ReviewJob, *, objective_identity: str) -> Payload:
        now = datetime.now(UTC)
        task = f"standing-review-{objective_identity}"
        result_key = f"premium:standing-result:{objective_identity}"
        with self.sessions() as db:
            if saved := db.get(PlatformEventRow, result_key):
                return {"state": "reused", "result": saved.key}
            grant = grant_row(db)
            if (
                not grant
                or grant.created_at + STANDING_DURATION <= now
                or db.get(PlatformEventRow, STOP) is not None
                or premium_mode(db) != "FREE_FIRST"
            ):
                return {"state": "standing_review_disabled"}
            rows = financial_rows(db, "reservation", STANDING_EXPERIMENT)
            if any(row.data["task"] == task and row.data["state"] != "cancelled" for row in rows):
                return {"state": "already_attempted"}
            plan = Plan.model_validate(grant.data["plan"])
            generation = grant.created_at
            scope = digest([STANDING_EXPERIMENT, plan.route.revision, plan.route.tag])
            if (recovery := circuit_open_until(db, scope, now)) and recovery > now:
                return {"state": "premium_circuit_open"}
            today = now.date().isoformat()
            if (
                sum(cost_totals(rows)) >= LIMITS.total
                or sum(cost_totals([row for row in rows if row.data["day"] == today]))
                >= LIMITS.daily
            ):
                return {"state": "budget_exhausted"}
        request = job.request(plan.route.model).model_copy(
            update={"task": task, "agent": "football_research"}
        )
        credential = self.adapter.credential()
        if bind_key(credential.get_secret_value()) != plan.key_binding:
            raise BudgetRejected("premium_credential_changed")
        route, key, balance = await self.metadata(
            credential, model=plan.route.model, endpoint=plan.route.tag
        )
        now = datetime.now(UTC)
        if not route.within(plan.route) or key.limit_usd != plan.provider_limit:
            raise BudgetRejected("reviewed_endpoint_or_pricing_changed")
        maximum = quote(request, route.pricing(), now).maximum_usd
        body = wire(request, route, None)
        with self.sessions() as db:
            account_check(db, key, balance, maximum)
        ledger = PremiumLedger(
            self.sessions,
            Authorization(
                experiment=STANDING_EXPERIMENT,
                expires_at=generation + STANDING_DURATION,
                provider_models=frozenset({(PROVIDER, plan.route.model)}),
                limits=LIMITS,
                approval=plan.fingerprint(),
            ),
        )
        reservation = ledger.reserve(
            request, route.pricing(), equivalent_result=False, now=datetime.now(UTC)
        )
        ledger.claim(reservation, datetime.now(UTC))
        try:
            receipt = await self.adapter.send(request, route, body, credential)
        except BaseException:
            ledger.reconcile(reservation, None)
            raise
        return self.complete(ledger, reservation, result_key, job, scope, receipt)

    def complete(
        self,
        ledger: PremiumLedger,
        reservation: str,
        result_key: str,
        job: ReviewJob,
        scope: str,
        receipt: Receipt,
    ) -> Payload:
        now = datetime.now(UTC)
        answer = None
        if receipt.outcome == "response" and receipt.content:
            try:
                from agentcore.platform.intelligence_transfer import Review

                answer = reviewed(
                    Review.model_validate_json(receipt.content).model_dump(mode="json"),
                    {fact.id: fact.statement for fact in job.packet.facts},
                )
            except (ValueError, ValidationError):
                pass
        outcome = (
            "validated"
            if answer
            else ("invalid_output" if receipt.outcome == "response" else receipt.outcome)
        )
        usage = receipt.usage() | {"outcome": outcome}
        with self.sessions.begin() as db:
            lock(db)
            ledger.write_receipt(
                db, reservation, receipt.actual_usd, usage=usage, valid=answer is not None
            )
            if receipt.outcome in {"token_limit_violation", "routing_violation", "byok_detected"}:
                record(
                    db,
                    STOP,
                    EventKind.PREMIUM,
                    "finance",
                    now,
                    {
                        "entry": "kill",
                        "reason": receipt.outcome,
                    },
                )
            record(
                db,
                f"{reservation}:attempt",
                EventKind.INFERENCE_ATTEMPT,
                PROVIDER,
                now,
                usage
                | {
                    "circuit": scope,
                    "purpose": "standing_football_review",
                    "dispatched": True,
                    "cost_usd": str(receipt.actual_usd) if receipt.actual_usd is not None else None,
                },
            )
            if answer:
                record(
                    db,
                    result_key,
                    EventKind.PREMIUM,
                    PROVIDER,
                    now,
                    {
                        "entry": RESULT,
                        "experiment": STANDING_EXPERIMENT,
                        "reservation": reservation,
                        "objective": job.packet.objective,
                        "review": answer.model_dump(mode="json"),
                        "application": "requires_controlled_experiment",
                    },
                )
        return {
            "state": outcome,
            "dispatched": True,
            "result": result_key if answer else None,
            "actual_usd": str(receipt.actual_usd) if receipt.actual_usd is not None else None,
        }

    async def reconcile(self) -> int:
        with self.sessions() as db:
            unresolved = [
                row
                for row in financial_rows(db, "reservation", STANDING_EXPERIMENT)
                if row.data["state"] == "dispatched"
            ]
        if not unresolved:
            return 0
        credential = self.adapter.credential()
        with self.sessions() as db:
            grant = grant_row(db)
            if not grant or (
                bind_key(credential.get_secret_value())
                != Plan.model_validate(grant.data["plan"]).key_binding
            ):
                raise BudgetRejected("premium_credential_changed")
        recovered = 0
        for row in unresolved:
            usage = row.data.get("usage")
            if not isinstance(usage, dict) or not isinstance(
                generation := usage.get("provider_generation"), str
            ):
                continue
            cost = await self.adapter.generation_cost(generation, credential)
            if cost is not None:
                PremiumLedger(self.sessions).reconcile(row.key, cost, usage=usage)
                recovered += 1
        return recovered
