"""Try a permitted free review before quoting a separately approved paid request."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from json import dumps
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, Field, ValidationError
from sqlalchemy.orm import Session, sessionmaker

from agentcore.contracts import Contract, Payload
from agentcore.platform.events import EventKind, record
from agentcore.platform.intelligence_transfer import KIND, SCHEMA, Packet, Review
from agentcore.platform.models import PlatformEventRow
from agentcore.providers.base import ChatMessage, DataClass, ProviderError, ProviderRequest
from agentcore.providers.efficiency import circuit_open_until, digest, single_flight
from agentcore.providers.openrouter_premium import (
    INSTRUCTION,
    PROVIDER,
    OpenRouterPremium,
    Route,
    parse_route,
    wire,
)
from agentcore.providers.premium_budget import (
    ON_DEMAND_EXPERIMENT,
    STOP,
    Authorization,
    BudgetRejected,
    Limits,
    PremiumLedger,
    PremiumResearch,
    cost_totals,
    financial_rows,
    kill,
    lock,
    premium_mode,
    quote,
)
from agentcore.providers.router import ModelRouter

PROTOCOL = "conditional-review-v1"


class ReviewJob(Contract):
    packet: Packet
    evidence_kind: Literal["public", "synthetic"]
    reason: str = Field(min_length=12, max_length=300)

    def request(self, model: str) -> PremiumResearch:
        packet = self.packet
        return PremiumResearch(
            task=f"review-{self.identity()}",
            kind=KIND[packet.scope],
            agent="conditional_review",
            objective=packet.objective,
            evidence={item.id: item.statement for item in packet.facts},
            deliverable=packet.deliverable,
            schema_=SCHEMA,
            justification=self.reason,
            provider=PROVIDER,
            model=model,
            output_cap=1024,
            reasoning_cap=2048,
            externally_permitted=True,
        )

    def identity(self) -> str:
        return digest([PROTOCOL, self.evidence_kind, self.packet.model_dump(mode="json"), SCHEMA])


class Proposal(Contract):
    task: str
    route: Route
    expires_at: AwareDatetime
    maximum: Decimal
    need: str
    objective: str
    deliverable: str

    def fingerprint(self) -> str:
        return digest(self.model_dump(mode="json"))

    def outline(self) -> Payload:
        return {
            "plan": self.fingerprint(),
            "task": self.task,
            "need": self.need,
            "objective": self.objective,
            "deliverable": self.deliverable,
            "model": self.route.model,
            "endpoint": self.route.tag,
            "revision": self.route.revision,
            "maximum_usd": str(self.maximum),
            "expires_at": self.expires_at.isoformat(),
            "pricing": self.route.pricing().model_dump(mode="json"),
        }


class Result(Contract):
    state: Literal["free", "premium", "reused", "free_unavailable"]
    review: Review | None = None
    paid_usd: Decimal | None = None
    reason: str | None = None


def bind_key(secret: str) -> str:
    return sha256(("conditional-openrouter:" + secret).encode("ascii")).hexdigest()


def reviewed(payload: Payload, evidence: Payload) -> Review:
    result = Review.model_validate(payload)
    result.verify_references(evidence)
    if not any(item.status in {"candidate", "hypothesis"} for item in result.findings):
        raise ValueError("No actionable research test in the review")
    return result


class OnDemandReview:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        router: ModelRouter | None,
        adapter: OpenRouterPremium,
    ) -> None:
        self.sessions, self.router, self.adapter = sessions, router, adapter

    def paid_policy(self, db: Session) -> bool:
        return premium_mode(db) == "FREE_FIRST" and db.get(PlatformEventRow, STOP) is None

    async def free(
        self,
        owner: UUID,
        job: ReviewJob,
        request: PremiumResearch,
    ) -> tuple[Review | None, str]:
        if not self.router:
            return None, "free_route_unavailable"
        agent = (
            "football_analysis" if self.router.catalog.for_agent("football_analysis") else "master"
        )
        packet = {
            "objective": request.objective,
            "deliverable": request.deliverable,
            "evidence": request.evidence,
            "review_scope": job.packet.scope,
        }
        query = ProviderRequest(
            model="",
            model_version="",
            schema_=request.schema_,
            messages=(
                ChatMessage(role="system", content=INSTRUCTION),
                ChatMessage(role="user", content=dumps(packet, separators=(",", ":"))),
            ),
            prompt_version=PROTOCOL,
            purpose="conditional_review",
            evidence_fingerprint=job.identity(),
            research_task=job.identity(),
            data_class=DataClass(job.evidence_kind),
            public_sharing_approved=True,
            budget_class="background_research",
            context_limit=8192,
            output_limit=1024,
        )
        # Do not count a mock response as a real review.
        if not any(m.provider != "mock" for m in self.router.candidates(agent, query)):
            return None, "free_route_unavailable"
        try:
            result = await self.router.interpret(
                owner,
                query,
                lambda payload: reviewed(payload, request.evidence),
                agent=agent,
            )
        except ProviderError as error:
            return None, error.code.value
        return result, "validated"

    async def run(
        self,
        owner: UUID,
        job: ReviewJob,
        model: str,
        endpoint: str,
        maximum: Decimal,
        confirm: Callable[[Proposal], None],
    ) -> Result:
        request = job.request(model)
        identity = job.identity()
        key = f"premium:conditional-review:{owner}:{identity}"
        with single_flight(self.sessions, digest([ON_DEMAND_EXPERIMENT, identity])) as acquired:
            if not acquired:
                raise BudgetRejected("duplicate_in_flight")
            with self.sessions() as db:
                if cached := db.get(PlatformEventRow, key):
                    answer = reviewed(
                        Review.model_validate(cached.data["review"]).model_dump(mode="json"),
                        request.evidence,
                    )
                    return Result(state="reused", review=answer, paid_usd=Decimal(0))
            result, reason = await self.free(owner, job, request)
            if result is not None:
                self.save(key, result, "free")
                return Result(state="free", review=result, paid_usd=Decimal(0))
            with self.sessions() as db:
                if not self.paid_policy(db):
                    return Result(state="free_unavailable", reason=reason, paid_usd=Decimal(0))
            return await self.paid(key, request, endpoint, maximum, reason, confirm)

    async def paid(
        self,
        key: str,
        request: PremiumResearch,
        endpoint: str,
        maximum: Decimal,
        need: str,
        confirm: Callable[[Proposal], None],
    ) -> Result:
        limits = Limits()
        if not maximum.is_finite() or not Decimal(0) < maximum <= limits.daily:
            raise BudgetRejected("invalid_premium_ceiling")
        with self.sessions() as db:
            rows = financial_rows(db, "reservation")
            if any(row.data["state"] == "dispatched" for row in rows):
                raise BudgetRejected("unreconciled_premium_request")
            if any(
                row.data.get("task") == request.task and row.data["state"] != "cancelled"
                for row in rows
            ):
                raise BudgetRejected("work_order_already_attempted")
        credential = self.adapter.credential()
        catalog = await self.adapter.zdr_catalog()
        now = datetime.now(UTC)
        route = parse_route(catalog, request.model, endpoint, now)
        bound = quote(request, route.pricing(), now).maximum_usd
        wire(request, route, None)
        if bound > maximum:
            raise BudgetRejected("quoted_cost_exceeds_ceiling")
        current = await self.adapter.key_status(credential)
        current.require_transfer_cap(bound)
        if current.usage_usd is None or current.usage_usd > sum(cost_totals(rows)) + Decimal(
            ".000001"
        ):
            raise BudgetRejected("unattributed_openrouter_usage")
        proposal = Proposal(
            task=request.task,
            route=route,
            expires_at=now + timedelta(minutes=15),
            maximum=bound,
            need=need,
            objective=request.objective,
            deliverable=request.deliverable,
        )
        scope = digest([ON_DEMAND_EXPERIMENT, route.model, route.revision, route.tag, request.kind])
        with self.sessions() as db:
            recovery = circuit_open_until(db, scope, now)
            if recovery and recovery > now:
                raise BudgetRejected("premium_circuit_open")
            paid, held = cost_totals(
                [row for row in rows if row.data["day"] == now.date().isoformat()]
            )
            if paid + held + bound > limits.daily:
                raise BudgetRejected("daily_budget")
        confirm(proposal)
        if proposal.expires_at <= datetime.now(UTC):
            raise BudgetRejected("approval_expired")
        fresh = await self.adapter.zdr_catalog()
        now = datetime.now(UTC)
        route = parse_route(fresh, request.model, endpoint, now)
        if not route.within(proposal.route):
            raise BudgetRejected("reviewed_endpoint_or_pricing_changed")
        account = await self.adapter.key_status(credential)
        account.require_transfer_cap(bound)
        with self.sessions.begin() as db:
            lock(db)
            if not self.paid_policy(db):
                raise BudgetRejected("conditional_premium_disabled")
            if account.usage_usd is None or account.usage_usd > (
                sum(cost_totals(financial_rows(db, "reservation"))) + Decimal(".000001")
            ):
                raise BudgetRejected("unattributed_openrouter_usage")
            record(
                db,
                f"premium:conditional-grant:{proposal.fingerprint()}",
                EventKind.PREMIUM,
                "local-operator",
                now,
                {
                    "entry": "conditional_grant",
                    "experiment": ON_DEMAND_EXPERIMENT,
                    "task": request.task,
                    "maximum_usd": str(bound),
                    "scope": request.kind,
                    "expires_at": proposal.expires_at.isoformat(),
                    "model": request.model,
                    "key_binding": bind_key(credential.get_secret_value()),
                },
            )
        auth = Authorization(
            experiment=ON_DEMAND_EXPERIMENT,
            expires_at=proposal.expires_at,
            provider_models=frozenset({(request.provider, request.model)}),
            limits=Limits(total=limits.total, daily=limits.daily, task=bound),
            approval=proposal.fingerprint(),
        )
        ledger = PremiumLedger(self.sessions, auth)
        body = wire(request, route, None)
        reservation = ledger.reserve(
            request, route.pricing(), equivalent_result=False, now=datetime.now(UTC)
        )
        ledger.claim(reservation, datetime.now(UTC))
        try:
            receipt = await self.adapter.send(request, route, body, credential)
        except BaseException:
            ledger.reconcile(reservation, None)
            raise
        answer = None
        if receipt.outcome == "response" and receipt.content:
            try:
                answer = reviewed(
                    Review.model_validate_json(receipt.content).model_dump(mode="json"),
                    request.evidence,
                )
            except (ValidationError, ValueError):
                pass
        outcome = (
            "validated"
            if answer
            else ("invalid_output" if receipt.outcome == "response" else receipt.outcome)
        )
        with self.sessions.begin() as db:
            lock(db)
            ledger.write_receipt(
                db,
                reservation,
                receipt.actual_usd,
                usage=receipt.usage() | {"outcome": outcome},
                valid=answer is not None,
            )
            if answer is not None:
                self.record_review(db, key, answer, "premium")
            record(
                db,
                f"premium:conditional-attempt:{reservation.rsplit(':', 1)[-1]}",
                EventKind.INFERENCE_ATTEMPT,
                PROVIDER,
                datetime.now(UTC),
                {
                    "outcome": outcome,
                    "circuit": scope,
                    "task": request.task,
                    "model": request.model,
                    "agent": request.agent,
                    "purpose": request.kind,
                    "inference": 1,
                    "fallback": False,
                    "dispatched": True,
                    "input_tokens": receipt.input_tokens,
                    "output_tokens": receipt.output_tokens,
                    "cost_usd": float(receipt.actual_usd)
                    if receipt.actual_usd is not None
                    else None,
                },
            )
        if receipt.outcome in {"token_limit_violation", "routing_violation", "byok_detected"}:
            kill(self.sessions, "conditional-route-violation")
        if answer is None:
            raise BudgetRejected(outcome)
        return Result(state="premium", review=answer, paid_usd=receipt.actual_usd)

    async def reconcile(self) -> int:
        credential = self.adapter.credential()
        binding = bind_key(credential.get_secret_value())
        pending: dict[str, Payload] = {}
        with self.sessions() as db:
            for row in financial_rows(db, "reservation", ON_DEMAND_EXPERIMENT):
                if row.data.get("state") != "dispatched":
                    continue
                usage = row.data.get("usage")
                if not isinstance(usage, dict) or not usage.get("provider_generation"):
                    continue
                grant = db.get(
                    PlatformEventRow, f"premium:conditional-grant:{row.data['approval']}"
                )
                if grant and grant.data.get("key_binding") == binding:
                    pending[row.key] = usage
        settled = 0
        for key, usage in pending.items():
            cost = await self.adapter.generation_cost(str(usage["provider_generation"]), credential)
            if cost is None:
                continue
            with self.sessions.begin() as db:
                lock(db)
                reservation = db.get(PlatformEventRow, key)
                if reservation and reservation.data.get("state") == "dispatched":
                    PremiumLedger.write_receipt(
                        db,
                        key,
                        cost,
                        usage=usage,
                        valid=usage.get("outcome") == "validated",
                    )
                    settled += 1
        return settled

    def save(self, key: str, answer: Review, source: str) -> None:
        with self.sessions.begin() as db:
            self.record_review(db, key, answer, source)

    @staticmethod
    def record_review(db: Session, key: str, answer: Review, source: str) -> None:
        record(
            db,
            key,
            EventKind.PREMIUM,
            source,
            datetime.now(UTC),
            {
                "entry": "conditional_result",
                "experiment": ON_DEMAND_EXPERIMENT,
                "review": answer.model_dump(mode="json"),
            },
        )
