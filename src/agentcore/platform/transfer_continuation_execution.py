"""Execute a newly authenticated continuation, preserving the closed parent grant."""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
from typing import Any

from pydantic import JsonValue, SecretStr, ValidationError
from sqlalchemy.orm import Session, sessionmaker

from agentcore.contracts import Payload
from agentcore.platform.events import EventKind, record
from agentcore.platform.intelligence_transfer import key_binding
from agentcore.platform.models import PlatformEventRow
from agentcore.platform.transfer_continuation import (
    INSTRUCTION,
    PROTOCOL,
    STATISTICAL,
    Order,
    Packet,
    Proposal,
    RecoveredIndependentReview,
    RecoveredStatisticalReview,
    Scope,
    StatisticalReview,
    packet_digest,
    review_projection,
    verified_order,
    verify_references,
)
from agentcore.providers.efficiency import circuit_open_until, digest, single_flight
from agentcore.providers.openrouter_premium import PROVIDER, OpenRouterPremium, parse_route, wire
from agentcore.providers.premium_budget import (
    CONTINUATION_EXPERIMENT,
    STOP,
    Authorization,
    BudgetRejected,
    Limits,
    PremiumLedger,
    cost_totals,
    financial_rows,
    kill,
    lock,
)

GRANT = "premium:transfer-019-2-grant"
CLOSED = "premium:transfer-019-2-closed"


def result_key(scope: Scope) -> str:
    return f"premium:transfer-019-2-result:{scope}"


def confirm_packets(plan: Proposal, packets: list[Packet], now: datetime) -> None:
    if plan.packets_sha256 != packet_digest(packets):
        raise BudgetRejected("continuation_packet_changed")
    if not plan.verified_at <= now < plan.prices_expire_at:
        raise BudgetRejected("continuation_plan_expired")


async def approve(
    sessions: sessionmaker[Session],
    adapter: OpenRouterPremium,
    plan: Proposal,
    packets: list[Packet],
    method: str,
) -> None:
    now = datetime.now(UTC)
    confirm_packets(plan, packets, now)
    key = adapter.credential()
    account = await adapter.key_status(key)
    account.require_transfer_cap(plan.maximum_planned_usd)
    with sessions.begin() as db:
        lock(db)
        if db.get(PlatformEventRow, STOP):
            raise BudgetRejected("emergency_stop")
        if db.get(PlatformEventRow, GRANT):
            raise BudgetRejected("continuation_already_authorized")
        spent, held = cost_totals(financial_rows(db, "reservation"))
        if spent != plan.parent_used_usd or held or account.usage_usd != spent:
            raise BudgetRejected("continuation_parent_spend_changed")
        record(
            db,
            GRANT,
            EventKind.PREMIUM,
            "local-operator",
            now,
            {
                "entry": "continuation_grant",
                "experiment": CONTINUATION_EXPERIMENT,
                "plan": plan.fingerprint(),
                "parent_plan": plan.parent_plan,
                "key_binding": key_binding(key.get_secret_value()),
                "operator_authentication": method,
                "expires_at": plan.prices_expire_at.isoformat(),
            },
        )


def stored_proposals(db: Session, plan: Proposal) -> dict[Scope, StatisticalReview]:
    results: dict[Scope, StatisticalReview] = {}
    for scope in STATISTICAL:
        row = db.get(PlatformEventRow, result_key(scope))
        if not row or row.data.get("plan") != plan.fingerprint():
            raise BudgetRejected("four_validated_statistical_proposals_required")
        contract = (
            RecoveredStatisticalReview if row.data.get("recovered_from") else StatisticalReview
        )
        results[scope] = contract.model_validate(row.data["review"])
    return results


def require_same_route(order: Order, current: Order) -> None:
    identity = (
        "model",
        "revision",
        "endpoint",
        "provider",
        "safety_retention",
        "total_completion_cap",
        "reasoning_mode",
    )
    bounds = (
        "input_token_bound",
        "input_per_million",
        "input_bound_per_million",
        "output_per_million",
        "reasoning_per_million",
        "request_fee",
        "maximum_usd",
    )
    if any(getattr(current, name) != getattr(order, name) for name in identity) or any(
        getattr(current, name) > getattr(order, name) for name in bounds
    ):
        raise BudgetRejected("continuation_route_or_price_changed")


class Continuation:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        adapter: OpenRouterPremium,
        retain_failed: Callable[[Scope, str], None] | None = None,
    ) -> None:
        self.sessions, self.adapter, self.retain_failed = sessions, adapter, retain_failed

    def check_grant(self, db: Session, plan: Proposal, key: SecretStr) -> None:
        if db.get(PlatformEventRow, STOP):
            raise BudgetRejected("emergency_stop")
        if db.get(PlatformEventRow, CLOSED):
            raise BudgetRejected("continuation_closed")
        grant = db.get(PlatformEventRow, GRANT)
        if (
            not grant
            or grant.data.get("plan") != plan.fingerprint()
            or grant.data.get("key_binding") != key_binding(key.get_secret_value())
        ):
            raise BudgetRejected("continuation_not_authorized")

    def recover(self, plan: Proposal, packets: list[Packet], scope: Scope, visible: bytes) -> None:
        """Admit a complete quarantined review after correcting its prose-length limit."""
        now = datetime.now(UTC)
        confirm_packets(plan, packets, now)
        if len(visible) > 8_000:
            raise BudgetRejected("continuation_review_not_recoverable")
        packet = next(item for item in packets if item.scope == scope)
        order = next(item for item in plan.orders if item.scope == scope)
        request = packet.request()
        contract = (
            RecoveredIndependentReview if scope == "independent" else RecoveredStatisticalReview
        )
        try:
            review = contract.model_validate_json(visible)
        except ValidationError:
            raise BudgetRejected("continuation_review_not_recoverable") from None
        verify_references(review, request.evidence)
        checksum = sha256(visible).hexdigest()
        with self.sessions.begin() as db:
            lock(db)
            self.check_grant(db, plan, self.adapter.credential())
            if db.get(PlatformEventRow, result_key(scope)):
                return
            attempts = [
                row
                for row in financial_rows(db, "reservation", CONTINUATION_EXPERIMENT)
                if row.data["task"] == request.task and row.data["state"] == "reconciled"
            ]
            if len(attempts) != 1:
                raise BudgetRejected("continuation_review_not_recoverable")
            attempt = attempts[0]
            usage = attempt.data.get("usage")
            if (
                not isinstance(usage, dict)
                or attempt.data.get("actual_usd") is None
                or attempt.data.get("model") != order.model
                or usage.get("finish_reason") != "stop"
                or usage.get("validation") != "compact_review_contract"
                or (
                    usage.get("visible_sha256") != checksum
                    and not (scope == "competition" and usage.get("visible_sha256") is None)
                )
            ):
                raise BudgetRejected("continuation_review_not_recoverable")
            record(
                db,
                result_key(scope),
                EventKind.PREMIUM,
                PROVIDER,
                now,
                {
                    "entry": "continuation_result",
                    "experiment": CONTINUATION_EXPERIMENT,
                    "plan": plan.fingerprint(),
                    "scope": scope,
                    "review": review.model_dump(mode="json"),
                    "provider": order.provider,
                    "revision": order.revision,
                    "cost_usd": attempt.data["actual_usd"],
                    "evidence": list[JsonValue](sorted(request.evidence)),
                    "recovered_from": attempt.key,
                    "recovery": "revalidated_prose_length",
                    "visible_sha256": checksum,
                },
            )

    async def run(
        self,
        plan: Proposal,
        packets: list[Packet],
        scope: Scope,
        *,
        summaries: dict[Scope, str] | None = None,
    ) -> Payload:
        now = datetime.now(UTC)
        confirm_packets(plan, packets, now)
        key = self.adapter.credential()
        packet = next((item for item in packets if item.scope == scope), None)
        if packet is None:
            raise BudgetRejected("continuation_scope_mismatch")
        if summaries is not None and scope != "independent":
            raise BudgetRejected("projections_reserved_for_independent_review")
        selected = next(order for order in plan.orders if order.scope == scope)
        with single_flight(self.sessions, digest(CONTINUATION_EXPERIMENT)) as held:
            if not held:
                raise BudgetRejected("duplicate_in_flight")
            with self.sessions() as db:
                self.check_grant(db, plan, key)
                previous = db.get(PlatformEventRow, result_key(scope))
                if previous:
                    return previous.data
                if any(
                    row.data["state"] == "dispatched" for row in financial_rows(db, "reservation")
                ):
                    raise BudgetRejected("unreconciled_premium_request")
                proposals = (
                    {
                        key: review_projection(review)
                        for key, review in stored_proposals(db, plan).items()
                    }
                    if scope == "independent"
                    else None
                )
                circuit = digest(
                    [
                        PROVIDER,
                        selected.model,
                        selected.revision,
                        selected.endpoint,
                        scope,
                        PROTOCOL,
                    ]
                )
                until = circuit_open_until(db, circuit, now)
                if until and until > now:
                    raise BudgetRejected("premium_circuit_open")
            return await self.send(
                plan,
                packet,
                selected,
                summaries if summaries is not None else proposals,
                circuit,
                key,
            )

    async def send(
        self,
        plan: Proposal,
        packet: Packet,
        selected: Order,
        proposals: dict[Scope, str] | None,
        circuit: str,
        key: SecretStr,
    ) -> Payload:
        endpoints, models, account = await asyncio.gather(
            self.adapter.zdr_catalog(), self.adapter.model_catalog(), self.adapter.key_status(key)
        )
        now = datetime.now(UTC)
        route = parse_route(endpoints, packet.model, packet.endpoint, now)
        model: dict[str, Any] = next(
            (row for row in models["data"] if row.get("id") == packet.model), {}
        )
        require_same_route(selected, verified_order(packet, route, model, now))
        request = packet.request(projections=proposals)
        account.require_transfer_cap(selected.maximum_usd)
        with self.sessions() as db:
            self.check_grant(db, plan, key)
            spent, held = cost_totals(financial_rows(db, "reservation"))
        if held or account.usage_usd is None or account.usage_usd > spent + Decimal("0.000001"):
            raise BudgetRejected("unattributed_or_unsettled_openrouter_usage")
        body = wire(
            request, route, packet.effort, instruction=INSTRUCTION, schema_name="compact_review"
        )
        authorization = Authorization(
            experiment=CONTINUATION_EXPERIMENT,
            expires_at=plan.prices_expire_at,
            provider_models=frozenset((PROVIDER, order.model) for order in plan.orders),
            limits=Limits(
                total=plan.maximum_program_usd,
                daily=plan.utc_daily_usd,
                task=max(order.maximum_usd for order in plan.orders),
            ),
            task_caps={f"task-019-2-{order.scope}": order.maximum_usd for order in plan.orders},
            task_models={
                f"task-019-2-{order.scope}": (PROVIDER, order.model) for order in plan.orders
            },
        )
        ledger = PremiumLedger(self.sessions, authorization)
        reservation = ledger.reserve(
            request, route.pricing(), equivalent_result=False, now=datetime.now(UTC)
        )
        ledger.claim(reservation, datetime.now(UTC))
        receipt = await self.adapter.send(request, route, body, key)
        reason = str(receipt.outcome)
        review: Payload | None = None
        try:
            review = packet.accept_receipt(receipt, request).model_dump(mode="json")
            reason = "validated"
        except BudgetRejected as error:
            if receipt.outcome == "response":
                reason = error.reason
        visible = receipt.content or receipt.incomplete_content
        usage = receipt.usage() | {"validation": reason, "request_sha256": digest(body)}
        if review is None and visible:
            usage["visible_sha256"] = sha256(visible.encode()).hexdigest()
        now = datetime.now(UTC)
        with self.sessions.begin() as db:
            lock(db)
            PremiumLedger.write_receipt(
                db,
                reservation,
                receipt.actual_usd,
                usage=usage,
                valid=review is not None,
            )
            if review is not None:
                result: Payload = {
                    "entry": "continuation_result",
                    "experiment": CONTINUATION_EXPERIMENT,
                    "plan": plan.fingerprint(),
                    "scope": packet.scope,
                    "review": review,
                    "provider": route.provider_name,
                    "revision": route.revision,
                    "cost_usd": str(receipt.actual_usd) if receipt.actual_usd is not None else None,
                    "evidence": list[JsonValue](sorted(request.evidence)),
                }
                if proposals is not None:
                    result["summaries"] = {key: value for key, value in proposals.items()}
                record(db, result_key(packet.scope), EventKind.PREMIUM, PROVIDER, now, result)
            record(
                db,
                f"premium:transfer-019-2-attempt:{reservation.removeprefix('premium:reservation:')}",
                EventKind.INFERENCE_ATTEMPT,
                PROVIDER,
                now,
                {
                    "outcome": reason,
                    "circuit": circuit,
                    "model": request.model,
                    "agent": request.agent,
                    "purpose": packet.scope,
                    "task": request.task,
                    "dispatched": True,
                    "inference": 1,
                    "fallback": False,
                    "input_tokens": receipt.input_tokens,
                    "output_tokens": receipt.output_tokens,
                    "cost_usd": float(receipt.actual_usd)
                    if receipt.actual_usd is not None
                    else None,
                },
            )
        if reason in {
            "token_limit_violation",
            "routing_violation",
            "byok_detected",
            "compact_review_token_limit",
        }:
            kill(self.sessions, "continuation-route-violation")
        if review is None:
            if self.retain_failed and visible:
                self.retain_failed(packet.scope, visible)
            raise BudgetRejected(reason)
        return result

    async def reconcile(self, plan: Proposal) -> int:
        key = self.adapter.credential()
        with self.sessions() as db:
            grant = db.get(PlatformEventRow, GRANT)
            if (
                not grant
                or grant.data.get("plan") != plan.fingerprint()
                or grant.data.get("key_binding") != key_binding(key.get_secret_value())
            ):
                raise BudgetRejected("continuation_not_authorized")
            outstanding = [
                (row.key, row.data.get("usage"))
                for row in financial_rows(db, "reservation", CONTINUATION_EXPERIMENT)
                if row.data["state"] == "dispatched"
            ]
        count = 0
        ledger = PremiumLedger(self.sessions)
        for reservation, usage in outstanding:
            if isinstance(usage, dict) and isinstance(
                generation := usage.get("provider_generation"), str
            ):
                if (cost := await self.adapter.generation_cost(generation, key)) is not None:
                    ledger.reconcile(
                        reservation, cost, usage=usage, valid=usage.get("validation") == "validated"
                    )
                    count += 1
        return count

    def close(self, plan: Proposal) -> None:
        with single_flight(self.sessions, digest(CONTINUATION_EXPERIMENT)) as held:
            if not held:
                raise BudgetRejected("duplicate_in_flight")
            with self.sessions.begin() as db:
                lock(db)
                self.check_grant(db, plan, self.adapter.credential())
                spent, reserved = cost_totals(
                    financial_rows(db, "reservation", CONTINUATION_EXPERIMENT)
                )
                if reserved:
                    raise BudgetRejected("unreconciled_premium_request")
                record(
                    db,
                    CLOSED,
                    EventKind.PREMIUM,
                    "local-operator",
                    datetime.now(UTC),
                    {
                        "entry": "continuation_closed",
                        "experiment": CONTINUATION_EXPERIMENT,
                        "plan": plan.fingerprint(),
                        "spent_usd": str(spent),
                    },
                )
