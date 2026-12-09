"""Local StatPal diagnostics and recording of account evidence."""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, date, datetime
from pathlib import Path

from agentcore.contracts import Payload
from agentcore.domains.football.providers import ProviderFault
from agentcore.domains.football.services import FootballService
from agentcore.domains.football.statpal_access import TRIAL_PATH, Trial, client_for, key_binding
from agentcore.domains.football.statpal_acquisition import SCHEDULED_REQUESTS, acquire
from agentcore.domains.football.statpal_catalog import discover
from agentcore.domains.football.statpal_lifecycle import status
from agentcore.domains.football.statpal_review import audit_day
from agentcore.local.control import replace_private
from agentcore.security.secret_files import read_private_bytes


def subcommands(football: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    actions = football.add_parser("statpal").add_subparsers(dest="statpal_action", required=True)
    actions.add_parser("status")
    actions.add_parser("discover")
    run = actions.add_parser("run")
    run.add_argument("--requests", type=int, default=SCHEDULED_REQUESTS)
    audit = actions.add_parser("audit")
    audit.add_argument("competition")
    audit.add_argument("day", type=date.fromisoformat)
    settings = actions.add_parser("record-trial")
    settings.add_argument("verified_evidence", type=Path)


def handle(football: FootballService, args: argparse.Namespace) -> Payload:
    sessions = football.repository.sessions
    action = args.statpal_action
    if action == "run":
        if not 1 <= args.requests <= 1_000:
            raise ProviderFault("statpal_batch_size_out_of_range")
        return asyncio.run(acquire(football, args.requests))
    if action == "status":
        try:
            trial = client_for(sessions).trial
        except ProviderFault:
            trial = None
        with sessions() as db:
            return status(db, datetime.now(UTC), trial)
    client = client_for(sessions)
    if action == "discover":
        return discover(client, football.enabled, probe=True).model_dump(mode="json")
    if action == "audit":
        if args.competition not in football.enabled:
            raise ProviderFault("statpal_competition_unprovisioned")
        return audit_day(football, args.competition, args.day)
    try:
        evidence = json.loads(read_private_bytes(args.verified_evidence, 8_000))
        if not isinstance(evidence, dict):
            raise ValueError
        trial = Trial.model_validate(
            {**evidence, "key_binding": key_binding(client.key), "verified_at": datetime.now(UTC)}
        )
        replace_private(TRIAL_PATH, trial.model_dump_json().encode())
    except (OSError, ValueError):
        raise ProviderFault("statpal_trial_evidence_invalid") from None
    with sessions() as db:
        return status(db, datetime.now(UTC), trial)
