"""Local owner controls for the one-time transfer program."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Protocol

from pydantic import SecretStr, TypeAdapter
from sqlalchemy.orm import sessionmaker

from agentcore.contracts import Payload
from agentcore.local.control import private_open, replace_private
from agentcore.local.openrouter_profiles import PREMIUM
from agentcore.local.service import database_for, scheduler_owner
from agentcore.platform import transfer_continuation as continuation
from agentcore.platform.events import EventKind, record
from agentcore.platform.intelligence_transfer import Packet, Plan, Transfer, approve, prepare
from agentcore.platform.models import PlatformEventRow
from agentcore.platform.on_demand_review import OnDemandReview, Proposal, ReviewJob
from agentcore.platform.specialists import model_router
from agentcore.platform.transfer_continuation_execution import GRANT as CONTINUATION_GRANT
from agentcore.platform.transfer_continuation_execution import Continuation
from agentcore.platform.transfer_continuation_execution import approve as approve_continuation
from agentcore.providers.openrouter_premium import OpenRouterPremium
from agentcore.providers.premium_budget import (
    TRANSFER_EXPERIMENT,
    BudgetRejected,
    financial_rows,
    lock,
    public_status,
    set_premium_mode,
)
from agentcore.security.secret_files import same_key
from agentcore.settings import Settings


def subcommands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    premium = commands.add_parser("premium").add_subparsers(dest="action", required=True)
    premium.add_parser("plan", help="Read endpoint metadata and prepare the one-time plan")
    premium.add_parser("standing-plan", help="Prepare bounded scheduled research without inference")
    standing = premium.add_parser("standing-approve", help="Authorize scheduled research locally")
    standing.add_argument("plan_id")
    premium.add_parser("standing-reconcile", help="Read outstanding scheduled research receipts")
    premium.add_parser("status", help="Read the local premium accounting state")
    policy = premium.add_parser("policy", help="Choose the local inference policy")
    policy.add_argument("mode", choices=("FREE_ONLY", "FREE_FIRST"))
    review = premium.add_parser("review", help="Try a free research review before any paid request")
    review.add_argument("packet", type=Path)
    review.add_argument("--model", required=True)
    review.add_argument("--endpoint", required=True)
    review.add_argument("--max-usd", required=True, type=Decimal)
    premium.add_parser("review-reconcile", help="Read outstanding review cost receipts")
    premium.add_parser("check-key", help="Inspect premium key limits without inference")
    premium.add_parser("continuation-plan", help="Price the separate TASK-019.2 continuation")
    continuation_approval = premium.add_parser(
        "continuation-approve", help="Confirm the separate plan locally"
    )
    continuation_approval.add_argument("plan_id")
    continuation_approval.add_argument("--macos-owner", action="store_true")
    continuation_run = premium.add_parser(
        "continuation-run", help="Run one authorized continuation order"
    )
    continuation_run.add_argument("scope", choices=(*continuation.STATISTICAL, "independent"))
    continuation_run.add_argument("--reviewed-summaries", action="store_true")
    premium.add_parser(
        "continuation-recover", help="Revalidate a complete local response without new inference"
    ).add_argument("scope", choices=(*continuation.STATISTICAL, "independent"))
    premium.add_parser("continuation-reconcile", help="Look up outstanding continuation receipts")
    premium.add_parser("continuation-close", help="Close the separate grant after settlement")
    approval = premium.add_parser("approve", help="Confirm a reviewed plan from a local terminal")
    approval.add_argument("plan_id")
    approval.add_argument(
        "--macos-owner", action="store_true", help="Authenticate in the macOS system dialog"
    )
    premium.add_parser("run", help="Execute one explicitly approved work order").add_argument(
        "track",
        choices=("architecture", "statistics", "independent"),
    )
    premium.add_parser("reconcile", help="Look up missing provider cost receipts")


def load_plan(path: Path) -> Plan:
    try:
        with private_open(path, os.O_RDONLY, "rb") as stream:
            return Plan.model_validate_json(stream.read(180_001))
    except (OSError, ValueError):
        raise BudgetRejected("transfer_plan_unavailable") from None


def authenticate_macos_owner() -> None:
    if sys.platform != "darwin" or os.getuid() == 0:
        raise BudgetRejected("macos_owner_authentication_unavailable")
    try:
        if os.stat("/dev/console").st_uid != os.getuid():
            raise BudgetRejected("macos_owner_authentication_unavailable")
        verified = subprocess.run(
            ["/usr/bin/swift", "scripts/authenticate_macos_owner.swift"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise BudgetRejected("macos_owner_authentication_unavailable") from None
    if verified.returncode != 0:
        raise BudgetRejected("macos_owner_authentication_required")


class OwnerPlan(Protocol):
    def fingerprint(self) -> str: ...

    def outline(self) -> Payload: ...


def confirm(
    plan: OwnerPlan,
    plan_id: str,
    settings: Settings,
    *,
    macos_owner: bool = False,
) -> None:
    if plan.fingerprint() != plan_id:
        raise BudgetRejected("plan_digest_mismatch")
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise BudgetRejected("local_interactive_authorization_required")
    if macos_owner:
        authenticate_macos_owner()
    else:
        entered = getpass.getpass("Local AgentCore operator key: ").strip()
        if not entered.isascii() or not same_key(SecretStr(entered), settings.operator_token):
            raise BudgetRejected("operator_authentication_required")
    print(json.dumps(plan.outline(), indent=2))
    print("Confirm that this dedicated OpenRouter key uses no BYOK and automatic top-up is off.")
    phrase = "AUTHORIZE " + plan_id[:12]
    if input(f"Type {phrase} to authorize this one-time plan: ") != phrase:
        raise BudgetRejected("owner_confirmation_required")


def handle(
    args: argparse.Namespace,
    runtime: Path,
    settings_for: Callable[[], Settings],
) -> None:
    adapter = OpenRouterPremium(runtime / "model-keys" / PREMIUM)
    location = runtime / "task019" / "plan.json"
    if args.action == "check-key":
        receipt = asyncio.run(adapter.key_status(adapter.credential()))
        print(receipt.model_dump_json(indent=2))
        return
    settings = settings_for()
    database = database_for(settings)
    sessions = sessionmaker(database)
    try:
        if args.action in {"standing-plan", "standing-approve", "standing-reconcile"}:
            from agentcore.platform.standing_review import Plan as StandingPlan
            from agentcore.platform.standing_review import StandingReview

            standing_review = StandingReview(sessions, adapter)
            path = runtime / "task024" / "standing-plan.json"
            if args.action == "standing-plan":
                standing_plan = asyncio.run(standing_review.prepare())
                replace_private(path, standing_plan.model_dump_json().encode())
                print(json.dumps(standing_plan.outline(), indent=2))
            elif args.action == "standing-approve":
                try:
                    with private_open(path, os.O_RDONLY, "rb") as stream:
                        standing_plan = StandingPlan.model_validate_json(stream.read(16001))
                except (OSError, ValueError):
                    raise BudgetRejected("standing_plan_unavailable") from None
                confirm(standing_plan, args.plan_id, settings, macos_owner=True)
                expiry = asyncio.run(standing_review.authorize(standing_plan))
                print(f"Standing research authorization recorded. Expires {expiry.isoformat()}.")
            else:
                print(f"Standing receipts recovered: {asyncio.run(standing_review.reconcile())}")
            return
        if args.action == "policy":
            with sessions.begin() as db:
                set_premium_mode(db, args.mode)
            print(f"Inference policy: {args.mode}. Paid requests require separate local approval.")
            return
        if args.action == "review":
            if not sys.stdin.isatty() or not sys.stdout.isatty():
                raise BudgetRejected("local_interactive_authorization_required")
            if (owner := scheduler_owner(settings, database)) is None:
                raise BudgetRejected("owner_identity_unavailable")
            try:
                with args.packet.open("rb") as stream:
                    job = ReviewJob.model_validate_json(stream.read(24_001))
            except (OSError, ValueError):
                raise BudgetRejected("invalid_conditional_review_packet") from None
            reviewer = OnDemandReview(sessions, model_router(settings, database), adapter)

            def approve_review(plan: Proposal) -> None:
                confirm(plan, plan.fingerprint(), settings, macos_owner=True)

            answer = asyncio.run(
                reviewer.run(owner, job, args.model, args.endpoint, args.max_usd, approve_review)
            )
            print(answer.model_dump_json(indent=2))
            return
        if args.action == "review-reconcile":
            settled = asyncio.run(OnDemandReview(sessions, None, adapter).reconcile())
            print(json.dumps({"reconciled": settled}))
            return
        if args.action == "status":
            with sessions() as db:
                print(json.dumps(public_status(db, datetime.now(UTC)), indent=2))
            return
        if args.action == "continuation-plan":
            with sessions() as db:
                if db.get(PlatformEventRow, CONTINUATION_GRANT):
                    raise BudgetRejected("continuation_already_authorized")
                status = public_status(db, datetime.now(UTC))
                previous = status["transfer"]
                if (
                    not isinstance(previous, dict)
                    or previous.get("settled") is not True
                    or not previous.get("application")
                    or status["emergency_stop"]
                    or Decimal(str(status["reserved_usd"])) != 0
                    or not isinstance(outline := previous.get("plan"), dict)
                    or not isinstance(parent := outline.get("plan"), str)
                ):
                    raise BudgetRejected("closed_transfer_evidence_required")
            continuation_packets = TypeAdapter(list[continuation.Packet]).validate_json(
                Path("config/premium/transfer-019-2.json").read_bytes()
            )
            proposal = asyncio.run(
                continuation.prepare(
                    adapter,
                    continuation_packets,
                    parent_plan=parent,
                    parent_used_usd=Decimal(str(status["actual_usd"])),
                    today_spent_usd=continuation.DAILY_CAP
                    - Decimal(str(status["daily_remaining_usd"])),
                )
            )
            replace_private(
                runtime / "task019-2" / "plan.json", proposal.model_dump_json(indent=2).encode()
            )
            print(json.dumps(proposal.outline(), indent=2))
            return
        if args.action.startswith("continuation-"):
            directory = runtime / "task019-2"
            try:
                with private_open(directory / "plan.json", os.O_RDONLY, "rb") as stream:
                    proposal = continuation.Proposal.model_validate_json(stream.read(90_000))
            except (OSError, ValueError):
                raise BudgetRejected("continuation_plan_unavailable") from None
            continuation_packets = TypeAdapter(list[continuation.Packet]).validate_json(
                Path("config/premium/transfer-019-2.json").read_bytes()
            )
            if args.action == "continuation-approve":
                confirm(proposal, args.plan_id, settings, macos_owner=args.macos_owner)
                asyncio.run(
                    approve_continuation(
                        sessions,
                        adapter,
                        proposal,
                        continuation_packets,
                        "macos_owner" if args.macos_owner else "operator_token",
                    )
                )
                print("Continuation plan authorized. Ordinary routing remains FREE_ONLY.")
            else:
                quarantine = directory / "quarantine"
                worker = Continuation(
                    sessions,
                    adapter,
                    lambda scope, content: replace_private(
                        quarantine / f"{proposal.fingerprint()}-{scope}.txt",
                        content.encode(),
                    ),
                )
                if args.action == "continuation-run":
                    summaries = None
                    if args.reviewed_summaries:
                        try:
                            path = directory / "independent-summaries.json"
                            with private_open(path, os.O_RDONLY, "rb") as stream:
                                summaries = TypeAdapter(
                                    dict[continuation.Scope, str]
                                ).validate_json(stream.read(5_000))
                        except (OSError, ValueError):
                            raise BudgetRejected("independent_summaries_unavailable") from None
                    result = asyncio.run(
                        worker.run(proposal, continuation_packets, args.scope, summaries=summaries)
                    )
                    print(json.dumps(result, indent=2))
                elif args.action == "continuation-recover":
                    path = quarantine / f"{proposal.fingerprint()}-{args.scope}.txt"
                    try:
                        with private_open(path, os.O_RDONLY, "rb") as stream:
                            visible = stream.read(8_001)
                    except OSError:
                        raise BudgetRejected("continuation_review_not_recoverable") from None
                    worker.recover(proposal, continuation_packets, args.scope, visible)
                    print("Continuation review recovered without a provider request.")
                elif args.action == "continuation-reconcile":
                    print(json.dumps({"reconciled": asyncio.run(worker.reconcile(proposal))}))
                else:
                    worker.close(proposal)
                    print("Continuation closed. Ordinary routing remains FREE_ONLY.")
            return
        if args.action == "plan":
            with sessions() as db:
                if financial_rows(db, "transfer_grant", TRANSFER_EXPERIMENT):
                    raise BudgetRejected("one_time_plan_already_sealed")
            source = Path("config/premium/transfer-019.json")
            packets = TypeAdapter(list[Packet]).validate_json(source.read_bytes())
            plan = asyncio.run(prepare(adapter, {packet.scope: packet for packet in packets}))
            with sessions.begin() as db:
                lock(db)
                if financial_rows(db, "transfer_grant", TRANSFER_EXPERIMENT):
                    raise BudgetRejected("one_time_plan_already_sealed")
                replace_private(location, plan.model_dump_json(indent=2).encode())
                record(
                    db,
                    f"premium:transfer-plan:{plan.fingerprint()}",
                    EventKind.PREMIUM,
                    "local-operator",
                    plan.as_of,
                    {
                        "entry": "transfer_plan",
                        "experiment": TRANSFER_EXPERIMENT,
                        "outline": plan.outline(),
                        "objectives": {item.track: item.packet.objective for item in plan.orders},
                    },
                )
            print(json.dumps(plan.outline(), indent=2))
            return
        plan = load_plan(location)
        transfer = Transfer(sessions, adapter)
        if args.action == "approve":
            confirm(plan, args.plan_id, settings, macos_owner=args.macos_owner)
            sealed = location.parent / f"sealed-{plan.fingerprint()}.json"
            replace_private(sealed, plan.model_dump_json(indent=2).encode())
            asyncio.run(
                approve(
                    sessions,
                    adapter,
                    plan,
                    True,
                    authentication="macos_owner" if args.macos_owner else "operator_token",
                )
            )
            print("One-time plan authorized. Production routing remains FREE_ONLY.")
        else:
            with sessions() as db:
                grants = financial_rows(db, "transfer_grant", TRANSFER_EXPERIMENT)
            if grants:
                plan_id = grants[0].data.get("plan")
                if (
                    not isinstance(plan_id, str)
                    or len(plan_id) != 64
                    or not all(char in "0123456789abcdef" for char in plan_id)
                ):
                    raise BudgetRejected("plan_digest_mismatch")
                plan = load_plan(location.parent / f"sealed-{plan_id}.json")
                if plan.fingerprint() != plan_id:
                    raise BudgetRejected("plan_digest_mismatch")
            if args.action == "reconcile":
                print(json.dumps({"reconciled": asyncio.run(transfer.reconcile(plan))}))
            else:
                print(asyncio.run(transfer.run(plan, args.track)).model_dump_json(indent=2))
    finally:
        database.dispose()
