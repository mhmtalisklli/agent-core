"""A reviewed one-time premium transfer, isolated from all scheduled/free routes."""

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from typing import Final, Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, JsonValue, SecretStr, ValidationError, model_validator
from sqlalchemy.orm import Session, sessionmaker

from agentcore.contracts import Contract, Payload
from agentcore.platform.events import EventKind, record
from agentcore.platform.models import PlatformEventRow
from agentcore.providers.efficiency import circuit_open_until, decision, digest, single_flight
from agentcore.providers.openrouter_premium import (
    INSTRUCTION,
    PROVIDER,
    OpenRouterPremium,
    Receipt,
    Route,
    parse_route,
    wire,
)
from agentcore.providers.premium_budget import (
    STOP,
    TRANSFER_CEILINGS,
    TRANSFER_EXPERIMENT,
    TRANSFER_SPENDABLE,
    Authorization,
    BudgetRejected,
    Limits,
    PremiumLedger,
    PremiumResearch,
    Track,
    cost_totals,
    financial_rows,
    kill,
    lock,
    quote,
)

PROTOCOL: Final = "transfer-019-v1"
PLAN_LIFETIME = timedelta(hours=24)
MODEL_ROUTES: dict[Track, tuple[str, str]] = {
    "architecture": ("openai/gpt-6.2-astra", "openai"),
    "statistics": ("google/gemini-4-neon", "google-vertex/global"),
    "independent": ("anthropic/claude-opus-5.5", "google-vertex/global"),
}
CAPS: dict[Track, Decimal] = {
    "architecture": Decimal("0.80"),
    "statistics": Decimal("0.40"),
    "independent": Decimal("0.60"),
}
KIND: dict[
    Track, Literal["architecture_review", "statistical_investigation", "independent_review"]
] = {
    "architecture": "architecture_review",
    "statistics": "statistical_investigation",
    "independent": "independent_review",
}
STATUS: list[JsonValue] = ["candidate", "hypothesis", "insufficient", "incompatible"]
PRIORITIES: list[JsonValue] = ["high", "normal"]
STRING: Payload = {"type": "string"}
DETAILS: Payload = {
    "title": STRING,
    "status": {"type": "string", "enum": STATUS},
    "priority": {"type": "string", "enum": PRIORITIES},
    "references": {"type": "array", "items": STRING},
    "recommendation": STRING,
    "verification": STRING,
    "risk": STRING,
}
SCHEMA: Payload = {
    "type": "object",
    "additionalProperties": False,
    "required": ["summary", "findings", "unresolved"],
    "properties": {
        "summary": STRING,
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": list[JsonValue](DETAILS),
                "properties": DETAILS,
            },
        },
        "unresolved": {"type": "array", "items": STRING},
    },
}


class Evidence(Contract):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]{1,63}$")
    statement: str = Field(min_length=1, max_length=1100)
    source: str = Field(min_length=1, max_length=180)


class Packet(Contract):
    version: Literal["transfer-019-v1"]
    scope: Track
    objective: str = Field(min_length=1, max_length=600)
    deliverable: str = Field(min_length=1, max_length=400)
    facts: tuple[Evidence, ...] = Field(min_length=3, max_length=20)

    @model_validator(mode="after")
    def unique_ids(self) -> "Packet":
        if len({item.id for item in self.facts}) != len(self.facts):
            raise ValueError("Duplicate evidence reference")
        return self


class Finding(Contract):
    title: str = Field(min_length=1, max_length=160)
    status: Literal["candidate", "hypothesis", "insufficient", "incompatible"]
    priority: Literal["high", "normal"]
    references: tuple[str, ...] = Field(min_length=1, max_length=12)
    recommendation: str = Field(min_length=1, max_length=850)
    verification: str = Field(min_length=1, max_length=850)
    risk: str = Field(min_length=1, max_length=500)


class Review(Contract):
    summary: str = Field(min_length=1, max_length=900)
    findings: tuple[Finding, ...] = Field(min_length=1, max_length=12)
    unresolved: tuple[str, ...] = Field(max_length=12)

    def verify_references(self, evidence: Payload) -> None:
        if any(not set(item.references) <= evidence.keys() for item in self.findings):
            raise ValueError("A review cited unsupported evidence")


class WorkOrder(Contract):
    packet: Packet
    route: Route
    effort: Literal["high"] = "high"
    output_cap: int = Field(ge=1024, le=8192)
    reasoning_cap: int = Field(ge=1024, le=8192)
    cap_usd: Decimal = Field(gt=0)

    @property
    def track(self) -> Track:
        return self.packet.scope

    def request(self, prior: Payload | None = None) -> PremiumResearch:
        evidence: Payload = {item.id: item.statement for item in self.packet.facts}
        return PremiumResearch(
            task=f"task-019-{self.track}",
            kind=KIND[self.track],
            track=self.track,
            agent="intelligence_transfer",
            objective=self.packet.objective,
            evidence=evidence | (prior or {}),
            deliverable=self.packet.deliverable,
            schema_=SCHEMA,
            justification="One-time bounded review of a verified architectural or research gap.",
            provider=PROVIDER,
            model=self.route.model,
            output_cap=self.output_cap,
            reasoning_cap=self.reasoning_cap,
            externally_permitted=True,
        )


class Plan(Contract):
    protocol: Literal["transfer-019-v1"] = PROTOCOL
    packet_policy: Literal["approved-derived-and-synthetic"] = "approved-derived-and-synthetic"
    as_of: AwareDatetime
    prompt_digest: str
    orders: tuple[WorkOrder, WorkOrder, WorkOrder]
    daily_usd: Decimal = Decimal("1")

    @model_validator(mode="after")
    def reviewed_policy(self) -> "Plan":
        if (
            self.daily_usd != Decimal("1")
            or tuple(order.track for order in self.orders) != tuple(MODEL_ROUTES)
            or any(
                order.cap_usd > CAPS[order.track]
                or (order.route.model, order.route.tag) != MODEL_ROUTES[order.track]
                for order in self.orders
            )
            or self.prompt_digest != digest([INSTRUCTION, SCHEMA, PROTOCOL])
        ):
            raise ValueError("Plan does not match the reviewed transfer protocol")
        return self

    def fingerprint(self) -> str:
        return digest(self.model_dump(mode="json"))

    def outline(self) -> Payload:
        return {
            "plan": self.fingerprint(),
            "verified_at": self.as_of.isoformat(),
            "daily_usd": str(self.daily_usd),
            "planned_tracks": [
                {
                    "track": order.track,
                    "model": order.route.model,
                    "revision": order.route.revision,
                    "endpoint": order.route.tag,
                    "provider": order.route.provider_name,
                    "safety_retention": order.route.safety_retention,
                    "prompt_per_million": str(order.route.prompt_per_million),
                    "completion_per_million": str(order.route.completion_per_million),
                    "reasoning_per_million": str(order.route.reasoning_per_million),
                    "upstream_request_fee": str(order.route.request_fee),
                    "track_ceiling": str(TRANSFER_CEILINGS[order.track]),
                    "dispatch_ceiling": str(order.cap_usd),
                    "release_plan_estimate": str(self.estimate(order)),
                    "completion_tokens_combined": order.output_cap + order.reasoning_cap,
                }
                for order in self.orders
            ],
        }

    def estimate(self, order: WorkOrder) -> Decimal:
        pricing = order.route.pricing()
        bound = quote(order.request(), pricing, self.as_of).maximum_usd
        if order.track != "independent":
            return bound
        # Bound the compact projection of the two earlier reviews and its JSON escaping.
        extra = pricing.input_per_million * Decimal(3500) / Decimal(1_000_000)
        return bound + (extra * (1 + pricing.surcharge)).quantize(Decimal("0.000001"))


async def prepare(adapter: OpenRouterPremium, packets: Mapping[Track, Packet]) -> Plan:
    catalog = await adapter.zdr_catalog()
    now = datetime.now(UTC)
    orders = [
        WorkOrder(
            packet=packets[track],
            route=parse_route(catalog, model, tag, now),
            cap_usd=CAPS[track],
            output_cap=4096 if track != "independent" else 3072,
            reasoning_cap=4096 if track != "independent" else 3072,
        )
        for track, (model, tag) in MODEL_ROUTES.items()
    ]
    plan = Plan(
        as_of=now,
        prompt_digest=digest([INSTRUCTION, SCHEMA, PROTOCOL]),
        orders=(orders[0], orders[1], orders[2]),
    )
    for order in orders:
        if plan.estimate(order) > order.cap_usd:
            raise BudgetRejected("plan_quote_exceeds_work_order_cap")
        wire(order.request(), order.route, order.effort)
    return plan


def grant_key(plan: Plan) -> str:
    return f"premium:transfer-grant:{plan.fingerprint()}"


def result_key(plan: Plan, track: Track) -> str:
    return f"premium:transfer-result:{track}:{plan.fingerprint()}"


def key_binding(secret: str) -> str:
    return sha256(("agentcore:transfer-019:" + secret).encode("ascii")).hexdigest()


def active_grant(db: Session, plan: Plan, secret: str, now: datetime) -> PlatformEventRow:
    if db.get(PlatformEventRow, STOP):
        raise BudgetRejected("emergency_stop")
    grant = db.get(PlatformEventRow, grant_key(plan))
    if not grant or grant.data.get("key_binding") != key_binding(secret):
        raise BudgetRejected("plan_not_authorized")
    if now >= datetime.fromisoformat(str(grant.data["expires_at"])):
        raise BudgetRejected("plan_authorization_expired")
    return grant


async def approve(
    sessions: sessionmaker[Session],
    adapter: OpenRouterPremium,
    plan: Plan,
    attested: Literal[True],
    *,
    authentication: Literal["operator_token", "macos_owner"] = "operator_token",
) -> None:
    """Register a plan already confirmed by the local authenticated operator."""
    if attested is not True:
        raise BudgetRejected("owner_confirmation_required")
    now = datetime.now(UTC)
    if not now - PLAN_LIFETIME < plan.as_of <= now:
        raise BudgetRejected("plan_expired")
    credential = adapter.credential()
    account = await adapter.key_status(credential)
    account.require_transfer_cap(min(plan.estimate(order) for order in plan.orders))
    if account.usage_usd != 0:
        # Start with a dedicated key so later receipts can be attributed and audited.
        raise BudgetRejected("transfer_key_already_used")
    with sessions.begin() as db:
        lock(db)
        if db.get(PlatformEventRow, STOP):
            raise BudgetRejected("emergency_stop")
        if financial_rows(db, "transfer_grant", TRANSFER_EXPERIMENT):
            raise BudgetRejected("one_time_program_already_authorized")
        record(
            db,
            grant_key(plan),
            EventKind.PREMIUM,
            "local-operator",
            now,
            {
                "entry": "transfer_grant",
                "experiment": TRANSFER_EXPERIMENT,
                "plan": plan.fingerprint(),
                "expires_at": (plan.as_of + PLAN_LIFETIME).isoformat(),
                "key_binding": key_binding(credential.get_secret_value()),
                "tracks": {name: str(ceiling) for name, ceiling in TRANSFER_CEILINGS.items()},
                "scope": [order.route.model for order in plan.orders],
                "operator_authentication": authentication,
                "ordinary_runtime_policy": "FREE_ONLY",
            },
        )


def authorization(plan: Plan, grant: PlatformEventRow) -> Authorization:
    return Authorization(
        experiment=TRANSFER_EXPERIMENT,
        expires_at=datetime.fromisoformat(str(grant.data["expires_at"])),
        provider_models=frozenset((PROVIDER, order.route.model) for order in plan.orders),
        limits=Limits(
            total=TRANSFER_SPENDABLE,
            daily=plan.daily_usd,
            task=max(order.cap_usd for order in plan.orders),
        ),
        tracks=TRANSFER_CEILINGS,
        task_caps={order.request().task: order.cap_usd for order in plan.orders},
    )


def earlier_findings(db: Session, plan: Plan) -> Payload:
    references: Payload = {}
    unavailable: Payload = {}
    reservations = financial_rows(db, "reservation", TRANSFER_EXPERIMENT)
    stages: tuple[Track, ...] = ("architecture", "statistics")
    for stage in stages:
        row = db.get(PlatformEventRow, result_key(plan, stage))
        if not row:
            # A settled malformed answer cannot be retried or supplied as evidence.
            if not any(
                entry.data.get("track") == stage
                and entry.data.get("state") == "reconciled"
                and entry.data.get("receipt") == "provider_reported"
                and isinstance(usage := entry.data.get("usage"), dict)
                and usage.get("validated") is False
                and usage.get("outcome") in {"response", "invalid_output"}
                for entry in reservations
            ):
                raise BudgetRejected("independent_review_requires_resolved_work_orders")
            unavailable[f"{stage}-review-status"] = "Attempt settled without a validated review."
            continue
        prior = Review.model_validate(row.data["review"])
        chosen = sorted(prior.findings, key=lambda item: item.priority != "high")[:2]
        for number, item in enumerate(chosen, 1):
            # A fixed English-only bounded projection avoids retransmitting raw model responses.
            recommendation = item.recommendation.encode("ascii", "replace")[:230].decode()
            test = item.verification.encode("ascii", "replace")[:160].decode()
            references[f"{stage}-proposal-{number}"] = {
                "status": item.status,
                "proposal": recommendation,
                "verification": test,
            }
    if not references:
        raise BudgetRejected("independent_review_requires_a_validated_review")
    return references | unavailable


def paid_circuit(route: Route, track: Track) -> str:
    return digest([PROVIDER, route.model, route.revision, route.tag, track, PROTOCOL])


class Transfer:
    def __init__(self, sessions: sessionmaker[Session], adapter: OpenRouterPremium):
        self.sessions, self.adapter = sessions, adapter

    def _reuse(self, row: PlatformEventRow, stage: Track) -> Review:
        result = Review.model_validate(row.data["review"])
        identifiers = row.data["evidence"]
        if not isinstance(identifiers, list):
            raise BudgetRejected("stored_evidence_unverified")
        result.verify_references({str(item): None for item in identifiers})
        decision(
            self.sessions,
            "premium_cache_hit",
            stage,
            provider=PROVIDER,
            agent="intelligence_transfer",
        )
        return result

    async def run(self, plan: Plan, stage: Track) -> Review:
        order = next(item for item in plan.orders if item.track == stage)
        now = datetime.now(UTC)
        with self.sessions() as db:
            if cached_review := db.get(PlatformEventRow, result_key(plan, stage)):
                return self._reuse(cached_review, stage)
        credential = self.adapter.credential()
        with self.sessions() as db:
            grant = active_grant(db, plan, credential.get_secret_value(), now)
            auth = authorization(plan, grant)
            prior = earlier_findings(db, plan) if stage == "independent" else None
        request = order.request(prior)
        with single_flight(
            self.sessions, digest([TRANSFER_EXPERIMENT, plan.fingerprint()])
        ) as acquired:
            if not acquired:
                raise BudgetRejected("duplicate_in_flight")
            with self.sessions() as db:
                if result := db.get(PlatformEventRow, result_key(plan, stage)):
                    return self._reuse(result, stage)
                rows = financial_rows(db, "reservation", TRANSFER_EXPERIMENT)
                if any(row.data["state"] == "dispatched" for row in rows):
                    raise BudgetRejected("unreconciled_premium_request")
                scope = paid_circuit(order.route, stage)
                until = circuit_open_until(db, scope, now)
                if until and until > now:
                    raise BudgetRejected("premium_circuit_open")
            if until:
                with single_flight(self.sessions, scope) as probe:
                    if not probe:
                        raise BudgetRejected("premium_circuit_probe_busy")
                    return await self._execute(plan, order, request, credential, auth, scope)
            return await self._execute(plan, order, request, credential, auth, scope)

    async def _execute(
        self,
        plan: Plan,
        order: WorkOrder,
        request: PremiumResearch,
        credential: SecretStr,
        auth: Authorization,
        scope: str,
    ) -> Review:
        catalog = await self.adapter.zdr_catalog()
        now = datetime.now(UTC)
        route = parse_route(catalog, order.route.model, order.route.tag, now)
        if not route.within(order.route):
            raise BudgetRejected("reviewed_endpoint_or_pricing_changed")
        verified = route.pricing()
        account = await self.adapter.key_status(credential)
        account.require_transfer_cap(quote(request, verified, now).maximum_usd)
        with self.sessions() as db:
            tracked, held = cost_totals(financial_rows(db, "reservation", TRANSFER_EXPERIMENT))
        if account.usage_usd is None or account.usage_usd > tracked + held + Decimal("0.000001"):
            raise BudgetRejected("unattributed_openrouter_usage")
        body = wire(request, route, order.effort)
        ledger = PremiumLedger(self.sessions, auth)
        now = datetime.now(UTC)
        reservation = ledger.reserve(request, verified, equivalent_result=False, now=now)
        ledger.claim(reservation, datetime.now(UTC))
        try:
            receipt = await self.adapter.send(request, route, body, credential)
        except BaseException:
            ledger.reconcile(reservation, None)
            raise
        return self._complete(plan, order, request, reservation, receipt, ledger, scope)

    def _complete(
        self,
        plan: Plan,
        order: WorkOrder,
        request: PremiumResearch,
        reservation: str,
        receipt: Receipt,
        ledger: PremiumLedger,
        scope: str,
    ) -> Review:
        result, outcome = None, str(receipt.outcome)
        validation_failure = None
        if receipt.content:
            try:
                review = Review.model_validate_json(receipt.content)
            except ValidationError:
                validation_failure = "review_contract"
            else:
                try:
                    review.verify_references(request.evidence)
                except ValueError:
                    validation_failure = "evidence_reference"
                else:
                    result = review
            if validation_failure:
                outcome = "invalid_output"
            else:
                outcome = "validated"
        ended = datetime.now(UTC)
        with self.sessions.begin() as db:
            lock(db)
            usage = receipt.usage() | {"validated": result is not None, "track": order.track}
            if validation_failure:
                usage["validation_failure"] = validation_failure
            ledger.write_receipt(
                db, reservation, receipt.actual_usd, usage=usage, valid=result is not None
            )
            record(
                db,
                f"premium:attempt:{uuid4()}",
                EventKind.INFERENCE_ATTEMPT,
                PROVIDER,
                ended,
                {
                    "outcome": outcome,
                    "circuit": scope,
                    "task": request.task,
                    "model": request.model,
                    "purpose": order.track,
                    "agent": request.agent,
                    "inference": 1,
                    "fallback": False,
                    "input_tokens": receipt.input_tokens,
                    "output_tokens": receipt.output_tokens,
                    "cost_usd": float(receipt.actual_usd)
                    if receipt.actual_usd is not None
                    else None,
                    "dispatched": True,
                },
            )
            if result is not None:
                data = result.model_dump(mode="json")
                record(
                    db,
                    result_key(plan, order.track),
                    EventKind.PREMIUM,
                    PROVIDER,
                    ended,
                    {
                        "entry": "transfer_result",
                        "experiment": TRANSFER_EXPERIMENT,
                        "track": order.track,
                        "plan": plan.fingerprint(),
                        "review": data,
                        "evidence": list[JsonValue](request.evidence),
                        "revision": order.route.revision,
                        "assessment": "pending_independent_review",
                    },
                )
        if outcome in {"token_limit_violation", "routing_violation", "byok_detected"}:
            kill(self.sessions, "premium-route-violation")
        if result is None:
            raise BudgetRejected(outcome)
        return result

    async def reconcile(self, plan: Plan) -> int:
        credential = self.adapter.credential()
        with self.sessions() as db:
            grant = db.get(PlatformEventRow, grant_key(plan))
            if not grant or grant.data.get("key_binding") != key_binding(
                credential.get_secret_value()
            ):
                raise BudgetRejected("plan_not_authorized")
            candidates = [
                (row.key, row.data.get("usage"))
                for row in financial_rows(
                    db,
                    "reservation",
                    TRANSFER_EXPERIMENT,
                )
                if row.data["state"] == "dispatched"
            ]
        completed = 0
        ledger = PremiumLedger(self.sessions)
        for key, usage in candidates:
            if not isinstance(usage, dict):
                continue
            generation = usage.get("provider_generation")
            if not isinstance(generation, str):
                continue
            if (cost := await self.adapter.generation_cost(generation, credential)) is not None:
                ledger.reconcile(key, cost, usage=usage, valid=usage.get("validated") is True)
                completed += 1
        return completed
