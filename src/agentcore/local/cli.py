from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import os
import plistlib
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import monotonic, sleep
from typing import Any
from uuid import uuid4

from psycopg.conninfo import conninfo_to_dict
from pydantic import SecretStr
from sqlalchemy.orm import Session

from agentcore.communication.contracts import Capability, OperatorBinding, OperatorIdentity
from agentcore.communication.engine import CommunicationEngine, provision_operator
from agentcore.communication.repository import CommunicationRepository
from agentcore.domains.football.alternative_sources import pitch_research, sportsdb_probe
from agentcore.domains.football.enrichment import enrich as enrich_football
from agentcore.domains.football.pitch_bulk import coverage as pitch_coverage
from agentcore.domains.football.pitch_bulk import pitch_bulk, recheck_mappings
from agentcore.domains.football.providers import ProviderFault
from agentcore.domains.football.supplemental import import_wyscout, squads
from agentcore.local.control import (
    Control,
    private_directory,
    private_open,
    replace_private,
    settings_file,
)
from agentcore.local.openrouter_profiles import FREE, PREMIUM, store_profile
from agentcore.local.premium_program import handle as handle_premium
from agentcore.local.premium_program import subcommands as premium_subcommands
from agentcore.local.service import (
    database_for,
    diagnostics,
    football_for,
    runs_for,
    schedule_plans,
    scheduler_owner,
    serve,
)
from agentcore.local.statpal_program import handle as handle_statpal
from agentcore.local.statpal_program import subcommands as statpal_subcommands
from agentcore.master.service import MasterAgent
from agentcore.platform.scheduler import Scheduler
from agentcore.platform.specialists import Specialists, model_router
from agentcore.providers.base import ProviderError, ProviderRequest
from agentcore.providers.catalog import ModelCatalog, ProviderRegistry
from agentcore.providers.discovery import discover_openrouter
from agentcore.providers.eligibility import revoke_attestation, save_attestation
from agentcore.providers.premium_budget import BudgetRejected, premium_mode
from agentcore.settings import Settings
from agentcore.telegram.api import TelegramAPI, TelegramError, read_token, token_value
from agentcore.telegram.pairing import PairingChallenge
from agentcore.telegram.provider import TelegramCommunicationProvider, account_for, verify_bot

RUNTIME = Path(".agentcore")
CONTROL = Control(RUNTIME)
MODULE = "agentcore.local.cli"


def managed_database(url: str, *, owner: bool) -> None:
    details = conninfo_to_dict(url)
    role = "agentcore_app" if owner else "agentcore_runtime"
    if (details.get("host"), details.get("port"), details.get("dbname"), details.get("user")) != (
        "127.0.0.1",
        "55432",
        "agentcore",
        role,
    ):
        raise ValueError("Local CLI requires the dedicated AgentCore database")


def local_settings(*, owner: bool = False) -> Settings:
    values = settings_file(RUNTIME / "postgres.env")
    if not owner:
        values.update(settings_file(RUNTIME / "runtime.env"))
    telegram_config = RUNTIME / "telegram.env"
    if telegram_config.exists():
        values.update(
            {
                key: value
                for key, value in settings_file(telegram_config).items()
                if key.startswith("AGENTCORE_TELEGRAM_")
            }
        )
    model_config = RUNTIME / "model.env"
    if model_config.exists():
        values.update(
            {
                key: value
                for key, value in settings_file(model_config).items()
                if key.startswith("AGENTCORE_MODEL_")
            }
        )
    platform = RUNTIME / "platform.env"
    if platform.exists():
        values.update(
            {
                key: value
                for key, value in settings_file(platform).items()
                if key.startswith(("AGENTCORE_SCHEDULER_", "AGENTCORE_FOOTBALL_"))
            }
        )
    database_url = values["AGENTCORE_DATABASE_URL"]
    managed_database(database_url, owner=owner)
    values["AGENTCORE_CHECKPOINT_DATABASE_URL"] = database_url
    options: dict[str, Any] = {
        key.removeprefix("AGENTCORE_").lower(): value
        for key, value in values.items()
        if key.removeprefix("AGENTCORE_").lower() in Settings.model_fields
    }
    return Settings(**options)


def run_postgres(command: str) -> None:
    subprocess.run([sys.executable, "scripts/local_postgres.py", command], check=True)


def setup() -> None:
    run_postgres("start")
    values = {**os.environ, **settings_file(RUNTIME / "postgres.env")}
    database_url = values["AGENTCORE_DATABASE_URL"]
    managed_database(database_url, owner=True)
    values["AGENTCORE_CHECKPOINT_DATABASE_URL"] = database_url
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env=values,
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "agentcore.cli", "setup-checkpoints"],
        env=values,
        check=True,
    )
    run_postgres("grant-runtime")


def start() -> None:
    private_directory(RUNTIME)
    if CONTROL.request("status") is not None:
        print("AgentCore service is already running.")
        return
    run_postgres("start")
    with private_open(
        RUNTIME / "agentcore.log", os.O_CREAT | os.O_WRONLY | os.O_APPEND, "ab"
    ) as log:
        child = subprocess.Popen(
            [sys.executable, "-m", MODULE, "serve"],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    deadline = monotonic() + 12
    while monotonic() < deadline:
        if CONTROL.request("status") is not None:
            print("AgentCore service started.")
            return
        if child.poll() is not None:
            break
        sleep(0.1)
    raise RuntimeError("AgentCore service did not start; inspect local logs")


def stop(*, database: bool = True, wait_seconds: int = 65) -> None:
    response = CONTROL.request("stop")
    if response is not None:
        deadline = monotonic() + wait_seconds
        while CONTROL.socket_path.exists():
            if monotonic() >= deadline:
                raise RuntimeError("AgentCore shutdown is still in progress")
            sleep(0.15)
    if database:
        run_postgres("stop")


def status(*, doctor: bool = False) -> None:
    result = CONTROL.request("status") or {"status": "stopped"}
    try:
        settings = local_settings()
        database = database_for(settings)
        try:
            result.update(diagnostics(database, settings))
        finally:
            database.dispose()
        if doctor and settings.model_enabled:
            try:
                model_config = ModelCatalog.load(settings.model_catalog)
                provider = ProviderRegistry().ollama
                result["local_models"] = {
                    model.id: asyncio.run(provider.revision(model.model, model.revision))
                    for model in model_config.models
                    if model.enabled and model.provider == "ollama"
                }
                result["model_concurrency_limit"] = 1
            except (ValueError, OSError, ProviderError):
                result["local_models"] = "unavailable"
        if doctor and settings.telegram_enabled:
            try:
                with telegram_api(settings) as api:
                    result["verified_bot"] = verify_bot(api).username
            except TelegramError as error:
                result["telegram_check"] = error.kind
    except Exception:
        result.setdefault("postgresql", "unavailable_or_unconfigured")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def logs() -> None:
    with private_open(RUNTIME / "agentcore.log", os.O_RDONLY, "rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size - 32768))
        print("\n".join(stream.read().decode("utf-8", errors="replace").splitlines()[-80:]))


def telegram_api(settings: Settings) -> TelegramAPI:
    return TelegramAPI(
        read_token(settings.telegram_token_file),
        connect_timeout=settings.telegram_connect_timeout,
        read_timeout=settings.telegram_read_timeout,
    )


def setup_telegram() -> None:
    if not sys.stdin.isatty():
        raise RuntimeError("Telegram setup requires a local interactive terminal")
    settings = local_settings(owner=True)
    token = token_value(getpass.getpass("New BotFather token: ").strip())
    with TelegramAPI(
        token,
        connect_timeout=settings.telegram_connect_timeout,
        read_timeout=settings.telegram_read_timeout,
    ) as api:
        bot = verify_bot(api)
    account = account_for(bot, None)
    private_directory(RUNTIME)
    replace_private(RUNTIME / "telegram.token", token.get_secret_value().encode("ascii"))
    replace_private(
        RUNTIME / "telegram.env",
        (
            f"AGENTCORE_TELEGRAM_ENABLED=true\nAGENTCORE_TELEGRAM_ACCOUNT_ID={account.id}\n"
            "AGENTCORE_TELEGRAM_TOKEN_FILE=.agentcore/telegram.token\n"
        ).encode("ascii"),
    )
    print(f"Verified @{bot.username}. Run the local pairing command before starting the service.")


def pair(workflows: list[str]) -> None:
    if not sys.stdin.isatty():
        raise RuntimeError("Pairing requires a local interactive terminal")
    if CONTROL.request("status") is not None:
        raise RuntimeError("Stop the local service before pairing")
    settings = local_settings(owner=True)
    if not settings.telegram_enabled:
        raise ValueError("Run telegram setup before pairing")
    database = database_for(settings)
    try:
        runs = runs_for(settings, database)
        allowed = {item.id for item in runs.workflows.definitions.values() if item.active}
        if not workflows or not set(workflows) <= allowed:
            raise ValueError("Pairing workflow allowlist contains unknown workflows")
        with telegram_api(settings) as api:
            bot = verify_bot(api)
            account = account_for(bot, settings.telegram_account_id)
            with runs.sessions.begin() as session:
                CommunicationRepository(session).provision_account(account)
            provider = TelegramCommunicationProvider(api, settings, bot, account)
            engine = CommunicationEngine(database, provider, MasterAgent(runs))
            challenge = PairingChallenge(account.id)
            with engine.start():
                print(f"Send the single-use challenge to @{bot.username} in a private chat:")
                print(challenge.phrase, flush=True)
                while challenge.candidate is None and monotonic() < challenge.deadline:
                    engine.poll(observe=challenge.observe, redact=challenge.is_challenge)
                    if provider.poll_error in {"invalid_token", "forbidden", "poll_conflict"}:
                        raise TelegramError(provider.poll_error)
                    sleep(0.2)
                if not challenge.candidate:
                    raise ValueError("Pairing challenge expired")
                sender, recipient = challenge.candidate
                print(f"Verified private Telegram user {sender}, chat {recipient}.")
                approved = input("Type yes to authorize this exact identity: ").strip() == "yes"
                sender, recipient = challenge.confirm(approved)
                operator = OperatorIdentity(
                    display_name="AgentCore owner",
                    capabilities=frozenset(Capability),
                    workflows=frozenset(workflows),
                )
                provision_operator(
                    runs.sessions,
                    account,
                    operator,
                    OperatorBinding(
                        account_id=account.id,
                        operator_id=operator.id,
                        sender_id=sender,
                        recipient_id=recipient,
                    ),
                )
            try:
                provider.register_commands()
            except TelegramError:
                print("Pairing saved. The optional command menu could not be registered.")
            else:
                print("Pairing saved and Turkish commands registered.")
    finally:
        database.dispose()


def model_key(provider: str) -> None:
    if not sys.stdin.isatty():
        raise RuntimeError("Provider setup requires a local interactive terminal")
    value = getpass.getpass(f"{provider} API key: ").strip()
    if not 16 <= len(value) <= 512 or not value.isascii() or any(c.isspace() for c in value):
        raise ValueError("Invalid API key format")
    directory = RUNTIME / "model-keys"
    if provider in {FREE, "openrouter-free", PREMIUM}:
        profile = PREMIUM if provider == PREMIUM else FREE
        store_profile(directory, profile, SecretStr(value))
    else:
        replace_private(directory / provider, value.encode("ascii"))
    print("Key stored locally. Saving a key does not grant paid usage.")


def model_status() -> None:
    settings = local_settings()
    catalog = ModelCatalog.load(settings.model_catalog)
    registry = ProviderRegistry()
    engine = database_for(settings)
    try:
        with Session(engine) as db:
            print(f"Policy: {premium_mode(db)}; ordinary inference budget: 0 USD.")
    finally:
        engine.dispose()
    for model in catalog.models:
        if not model.enabled:
            state = "disabled"
        else:
            try:
                if model.provider == "ollama":
                    asyncio.run(registry.ollama.revision(model.model, model.revision))
                elif model.provider != "mock":
                    asyncio.run(
                        registry.cloud[model.provider].verify_free(
                            ProviderRequest(
                                model=model.model,
                                model_version=model.revision,
                                prompt_version="diagnostic",
                            )
                        )
                    )
            except ProviderError as error:
                state = error.code
            else:
                state = "verified"
        print(f"{model.id} {model.provider}/{model.model} {state}")


def launchd_template() -> None:
    root = Path.cwd()
    postgres_bin = shutil.which("pg_ctl")
    if postgres_bin is None:
        raise ValueError("PostgreSQL tools must be on PATH when generating the template")
    value = {
        "Label": "local.agentcore",
        "ProgramArguments": [sys.executable, "-m", MODULE, "foreground"],
        "WorkingDirectory": str(root),
        "RunAtLoad": True,
        "Umask": 0o077,
        "EnvironmentVariables": {
            "PATH": f"{Path(postgres_bin).parent}:/usr/bin:/bin:/usr/sbin:/sbin"
        },
        "StandardOutPath": str(root / RUNTIME / "launchd.log"),
        "StandardErrorPath": str(root / RUNTIME / "launchd.log"),
    }
    sys.stdout.buffer.write(plistlib.dumps(value))


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage the checkout-owned AgentCore service")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in (
        "setup",
        "start",
        "stop",
        "restart",
        "status",
        "logs",
        "doctor",
        "serve",
        "foreground",
        "launchd-template",
    ):
        operation = commands.add_parser(command)
        if command == "restart":
            operation.add_argument(
                "--app-only", action="store_true", help="Keep PostgreSQL running"
            )
    telegram = commands.add_parser("telegram").add_subparsers(dest="action", required=True)
    telegram.add_parser("setup")
    telegram.add_parser("verify")
    telegram.add_parser("pair").add_argument(
        "--workflows",
        default="deterministic,approval",
        help="Comma-separated allowlist of workflows for the new operator",
    )
    premium_subcommands(commands)
    model = commands.add_parser("model").add_subparsers(dest="action", required=True)
    model.add_parser("status")
    model.add_parser("owner-verified").add_argument("provider", choices=["gemini", "groq"])
    model.add_parser("revoke-free").add_argument("provider", choices=["gemini", "groq"])
    discovery = model.add_parser("discover")
    discovery.add_argument("--free", action="store_true")
    model.add_parser("verify-openrouter").add_argument("model")
    model.add_parser("check-key").add_argument("provider", choices=["gemini", "groq"])
    model.add_parser("key").add_argument(
        "provider",
        choices=[
            "gemini",
            "groq",
            "openrouter",
            "openrouter-free",
            "openrouter-premium",
            "deepseek",
            "bedrock",
            "huggingface",
        ],
    )
    football = commands.add_parser("football").add_subparsers(dest="action", required=True)
    football.add_parser("promotion").add_argument(
        "operation", choices=["status", "pause", "resume"]
    )
    football.add_parser("key").add_argument(
        "provider", choices=["football_data", "api_ninjas", "pitchapi", "statpal"]
    )
    football_enrich = football.add_parser("enrich")
    football_enrich.add_argument(
        "provider", choices=["football_data", "openligadb", "football_charts"]
    )
    football_enrich.add_argument("competition")
    football_enrich.add_argument("--season")
    football_enrich.add_argument("--owner-free", action="store_true", required=True)
    football_squads = football.add_parser("squads")
    football_squads.add_argument("competition")
    football_squads.add_argument("--owner-free", action="store_true", required=True)
    football.add_parser("wyscout").add_argument("archive")
    pitch = football.add_parser("pitch-research")
    pitch.add_argument("competition", nargs="?")
    pitch.add_argument("--owner-free", action="store_true", required=True)
    bulk = football.add_parser("pitch-bulk")
    bulk.add_argument("--requests", type=int, default=0)
    bulk.add_argument("--refresh", action="store_true")
    football.add_parser("pitch-coverage")
    football.add_parser("pitch-reconcile")
    football.add_parser("sportsdb-probe")
    recovery = football.add_parser(
        "recover", help="Evaluate a sealed unaudited historical forecast"
    )
    recovery.add_argument("day")
    recovery.add_argument("origin_run")
    statpal_subcommands(football)
    platform = commands.add_parser("schedule")
    platform.add_argument("action", choices=["list", "run", "pause", "resume"])
    platform.add_argument("name", nargs="?")
    arguments = parser.parse_args()
    command = arguments.command
    if command == "football":
        if arguments.action == "promotion":
            from agentcore.domains.football.research.context_lifecycle import control, inventory
            from agentcore.local.premium_program import authenticate_macos_owner
            from agentcore.providers.premium_budget import BudgetRejected

            if arguments.operation != "status":
                if not sys.stdin.isatty():
                    raise SystemExit("Promotion control requires a local interactive terminal")
                try:
                    authenticate_macos_owner()
                except BudgetRejected as error:
                    raise SystemExit(str(error)) from None
            engine = database_for(local_settings())
            try:
                with Session(engine) as session, session.begin():
                    now = datetime.now(UTC)
                    if arguments.operation == "status":
                        print(json.dumps(inventory(session, now), ensure_ascii=False, indent=2))
                    else:
                        control(session, now, arguments.operation == "pause")
                        print(f"Automatic promotion {arguments.operation} confirmed")
            finally:
                engine.dispose()
            return
        if arguments.action in {
            "enrich",
            "squads",
            "wyscout",
            "pitch-research",
            "sportsdb-probe",
            "pitch-bulk",
            "pitch-coverage",
            "pitch-reconcile",
            "recover",
            "statpal",
        }:
            settings = local_settings()
            database = database_for(settings)
            try:
                service = football_for(settings, database)
                if not service or (
                    getattr(arguments, "competition", None) is not None
                    and arguments.competition not in service.enabled
                ):
                    raise ValueError("Competition not provisioned")
                if arguments.action == "recover":
                    from datetime import date
                    from uuid import UUID

                    from agentcore.domains.football.daily.historical_recovery import recover

                    output = recover(
                        service, date.fromisoformat(arguments.day), UUID(arguments.origin_run)
                    )
                    print(json.dumps(output, ensure_ascii=False, indent=2))
                    return
                if arguments.action == "statpal":
                    try:
                        print(json.dumps(handle_statpal(service, arguments), ensure_ascii=False))
                    except ProviderFault as error:
                        raise SystemExit(str(error)) from None
                    return
                report: dict[str, int] | dict[str, int | str] | dict[str, object]
                if arguments.action == "wyscout":
                    report = import_wyscout(service, arguments.archive)
                elif arguments.action == "squads":
                    report = asyncio.run(squads(service, arguments.competition))
                elif arguments.action == "pitch-research":
                    report = asyncio.run(pitch_research(service, arguments.competition))
                elif arguments.action == "pitch-bulk":
                    report = asyncio.run(
                        pitch_bulk(service, maximum=arguments.requests, refresh=arguments.refresh)
                    )
                elif arguments.action == "pitch-reconcile":
                    report = recheck_mappings(service)
                elif arguments.action == "pitch-coverage":
                    report = pitch_coverage(service)
                elif arguments.action == "sportsdb-probe":
                    report = asyncio.run(sportsdb_probe(service.repository, service.current))
                else:
                    report = asyncio.run(
                        enrich_football(
                            service, arguments.provider, arguments.competition, arguments.season
                        )
                    )
                print(json.dumps(report, ensure_ascii=False))
            finally:
                database.dispose()
        else:
            if not sys.stdin.isatty():
                raise SystemExit("Football credentials require a local interactive terminal")
            key = getpass.getpass(f"{arguments.provider} token: ").strip()
            if not 16 <= len(key) <= 512 or not key.isascii() or any(c.isspace() for c in key):
                raise SystemExit("Invalid token format")
            replace_private(RUNTIME / "football-keys" / arguments.provider, key.encode("ascii"))
            if arguments.provider == "statpal":
                print("StatPal key stored locally. Trial access is verified separately.")
            else:
                print(
                    "Key stored locally. Free-account approval and source configuration "
                    "are required."
                )
    elif command == "schedule":
        settings = local_settings()
        if not settings.scheduler_enabled:
            raise SystemExit("Platform scheduler is disabled")
        database = database_for(settings)
        try:
            owner = scheduler_owner(settings, database)
            if owner is None:
                raise SystemExit("No unique active platform operator")
            specialists = Specialists(settings, database, dict, model_router(settings, database))
            scheduler = Scheduler(
                runs_for(settings, database, specialists, football_for(settings, database)),
                schedule_plans(settings, database),
                lambda: owner,
            )
            if arguments.action == "list":
                for key in scheduler.plans:
                    print(scheduler.control(key, "read", owner, uuid4()))
            elif arguments.name:
                print(scheduler.control(arguments.name, arguments.action, owner, uuid4()))
            else:
                raise SystemExit("A provisioned schedule name is required")
        finally:
            database.dispose()
    elif command == "setup":
        setup()
    elif command == "start":
        start()
    elif command == "stop":
        stop()
    elif command == "restart":
        stop(database=not arguments.app_only, wait_seconds=300 if arguments.app_only else 65)
        start()
    elif command == "status" or command == "doctor":
        status(doctor=command == "doctor")
    elif command == "logs":
        logs()
    elif command == "launchd-template":
        launchd_template()
    elif command in {"serve", "foreground"}:
        if command == "foreground":
            run_postgres("start")
        serve(local_settings(), CONTROL)
    elif command == "premium":
        # Only local premium settlement may change an existing platform event.
        owner_operation = arguments.action in {
            "review",
            "review-reconcile",
            "run",
            "reconcile",
            "continuation-run",
            "continuation-reconcile",
        }
        handle_premium(arguments, RUNTIME, partial(local_settings, owner=owner_operation))
    elif command == "model":
        if arguments.action == "owner-verified":
            verified = save_attestation(
                arguments.provider, RUNTIME / "model-keys" / arguments.provider
            )
            print(f"{verified.provider} OWNER_VERIFIED until {verified.expires_at.isoformat()}")
        elif arguments.action == "revoke-free":
            revoke_attestation(RUNTIME / "model-keys" / arguments.provider)
            print("Local free-tier attestation revoked.")
        elif arguments.action == "key":
            model_key(arguments.provider)
        elif arguments.action == "discover":
            print(
                json.dumps(
                    [
                        item.model_dump(mode="json")
                        for item in discover_openrouter(free_only=arguments.free)
                    ],
                    indent=2,
                )
            )
        elif arguments.action == "check-key":
            provider = ProviderRegistry().cloud[arguments.provider]
            try:
                asyncio.run(provider.check_catalog_access())
            except ProviderError as error:
                raise SystemExit(f"Model catalog authentication: {error.code}") from None
            print("Catalog authentication verified. Inference eligibility is checked separately.")
        elif arguments.action == "verify-openrouter":
            try:
                asyncio.run(
                    ProviderRegistry()
                    .cloud["openrouter"]
                    .verify_free(
                        ProviderRequest(
                            model=arguments.model,
                            model_version="unverified",
                            prompt_version="diagnostic",
                        )
                    )
                )
            except ProviderError as error:
                raise SystemExit(f"OpenRouter eligibility: {error.code}") from None
            print("OpenRouter free account and zero-price model verified. No inference sent.")
        else:
            model_status()
    elif arguments.action == "setup":
        setup_telegram()
    elif arguments.action == "pair":
        pair(arguments.workflows.split(","))
    else:
        settings = local_settings(owner=True)
        with telegram_api(settings) as api:
            bot = verify_bot(api)
            print(f"Verified @{bot.username}. No active webhook.")


if __name__ == "__main__":
    try:
        main()
    except BudgetRejected as error:
        raise SystemExit(f"Premium transfer: {error.reason}.") from None
    except TelegramError as error:
        raise SystemExit(f"Telegram unavailable ({error.kind}).") from None
    except subprocess.CalledProcessError:
        raise SystemExit("A local setup operation failed. Inspect local service status.") from None
    except Exception:
        raise SystemExit(
            "AgentCore command failed. Check local configuration and service status."
        ) from None
