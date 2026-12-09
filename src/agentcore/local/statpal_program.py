"""Local StatPal diagnostics and recording of account evidence."""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import AwareDatetime, TypeAdapter

from agentcore.contracts import Payload
from agentcore.domains.football.providers import ProviderFault
from agentcore.domains.football.services import FootballService
from agentcore.domains.football.statpal_access import (
    LOCAL_CUTOFF_PATH,
    STOP_BUFFER,
    TRIAL_PATH,
    Trial,
    client_for,
    key_binding,
)
from agentcore.domains.football.statpal_acquisition import acquire
from agentcore.domains.football.statpal_catalog import discover
from agentcore.domains.football.statpal_lifecycle import status
from agentcore.domains.football.statpal_review import audit_day
from agentcore.domains.football.statpal_temporal import archive_experiment
from agentcore.local.control import replace_private
from agentcore.security.secret_files import read_private_bytes


def subcommands(football: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    actions = football.add_parser("statpal").add_subparsers(dest="statpal_action", required=True)
    actions.add_parser("status")
    actions.add_parser("temporal")
    cutoff = actions.add_parser("cutoff")
    cutoff.add_argument("local_until")
    actions.add_parser("discover")
    run = actions.add_parser("run")
    run.add_argument("--requests", type=int)
    audit = actions.add_parser("audit")
    audit.add_argument("competition")
    audit.add_argument("day", type=date.fromisoformat)
    settings = actions.add_parser("record-trial")
    settings.add_argument("verified_evidence", type=Path)


def handle(football: FootballService, args: argparse.Namespace) -> Payload:
    sessions = football.repository.sessions
    action = args.statpal_action
    if action == "run":
        if args.requests is not None and args.requests < 1:
            raise ProviderFault("statpal_batch_size_out_of_range")
        return asyncio.run(acquire(football, args.requests))
    if action == "temporal":
        return archive_experiment(football, datetime.now(UTC))
    if action == "cutoff":
        try:
            until = TypeAdapter(AwareDatetime).validate_python(args.local_until)
        except ValueError:
            raise ProviderFault("statpal_local_cutoff_invalid") from None
        if until <= datetime.now(UTC) + STOP_BUFFER:
            raise ProviderFault("statpal_local_cutoff_closed")
        replace_private(LOCAL_CUTOFF_PATH, json.dumps(until.isoformat()).encode())
        return {"local_until": until.isoformat(), "stop_at": (until - STOP_BUFFER).isoformat()}
    if action == "status":
        try:
            trial = client_for(sessions).trial
        except ProviderFault:
            trial = None
        with sessions() as db:
            return status(
                db, datetime.now(UTC), trial, football.statpal_seasons, tuple(football.enabled)
            )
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
        return status(
            db,
            datetime.now(UTC),
            client_for(sessions).trial,
            football.statpal_seasons,
            tuple(football.enabled),
        )
