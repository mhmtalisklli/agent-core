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
from pathlib import Path

from pydantic import SecretStr, TypeAdapter
from sqlalchemy.orm import sessionmaker

from agentcore.local.control import private_open, replace_private
from agentcore.local.openrouter_profiles import PREMIUM
from agentcore.local.service import database_for
from agentcore.platform.events import EventKind, record
from agentcore.platform.intelligence_transfer import Packet, Plan, Transfer, approve, prepare
from agentcore.providers.openrouter_premium import OpenRouterPremium
from agentcore.providers.premium_budget import (
    TRANSFER_EXPERIMENT,
    BudgetRejected,
    financial_rows,
    lock,
    public_status,
)
from agentcore.security.secret_files import same_key
from agentcore.settings import Settings


def subcommands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    premium = commands.add_parser("premium").add_subparsers(dest="action", required=True)
    premium.add_parser("plan", help="Read endpoint metadata and prepare the one-time plan")
    premium.add_parser("status", help="Read the local premium accounting state")
    premium.add_parser("check-key", help="Inspect premium key limits without inference")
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


def confirm(plan: Plan, plan_id: str, settings: Settings, *, macos_owner: bool = False) -> None:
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
        if args.action == "status":
            with sessions() as db:
                print(json.dumps(public_status(db, datetime.now(UTC)), indent=2))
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
