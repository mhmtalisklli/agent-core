import re
from enum import StrEnum
from uuid import UUID

from pydantic import ValidationError

from agentcore.communication.contracts import Capability, NotificationPriority
from agentcore.contracts import Contract, Payload, StartRun
from agentcore.master.delegation import DelegationRequest


class CommandName(StrEnum):
    START = "start"
    HELP = "help"
    STATUS = "status"
    AGENTS = "agents"
    WORKFLOWS = "workflows"
    TASKS = "tasks"
    TASK = "task"
    RUN = "run"
    BATCH = "batch"
    BATCHSTATUS = "batchstatus"
    CAPABILITIES = "capabilities"
    SCHEDULES = "schedules"
    SCHEDULE = "schedule"
    SCHEDULEPAUSE = "schedulepause"
    SCHEDULERESUME = "scheduleresume"
    RUNNOW = "runnow"
    SYSTEMHEALTH = "systemhealth"
    MODELRESEARCH = "modelresearch"
    EVALUATE = "evaluate"
    EVALUATIONRESULTS = "evaluationresults"
    FOOTBALLCOVERAGE = "footballcoverage"
    FOOTBALLDATASTATUS = "footballdatastatus"
    FOOTBALLRESEARCHSOURCES = "footballresearchsources"
    FOOTBALLMISSING = "footballmissing"
    FOOTBALLMODELS = "footballmodels"
    MODELTRAIN = "modeltrain"
    BACKTEST = "backtest"
    BACKTESTRESULTS = "backtestresults"
    FOOTBALLRESEARCH = "footballresearch"
    PREDICTIONAUDIT = "predictionaudit"
    FOOTBALL = "football"
    LEAGUES = "leagues"
    FIXTURES = "fixtures"
    RESULTS = "results"
    STANDINGS = "standings"
    TEAM = "team"
    FOOTBALLSYNC = "footballsync"
    FOOTBALLSOURCES = "footballsources"
    FOOTBALLQUALITY = "footballquality"
    FOOTBALLDIGEST = "footballdigest"
    CANCEL = "cancel"
    APPROVALS = "approvals"
    APPROVE = "approve"
    REJECT = "reject"
    ERRORS = "errors"
    COST = "cost"
    NOTIFICATIONS = "notifications"
    STYLE = "style"
    REPORT = "report"
    MODELS = "models"
    MODELSTATUS = "modelstatus"
    QUOTA = "quota"
    MODELPERFORMANCE = "modelperformance"


CAPABILITIES = {
    CommandName.STATUS: Capability.STATUS,
    CommandName.AGENTS: Capability.AGENTS,
    CommandName.WORKFLOWS: Capability.RUNS,
    CommandName.TASKS: Capability.RUNS,
    CommandName.TASK: Capability.RUNS,
    CommandName.REPORT: Capability.RUNS,
    CommandName.RUN: Capability.SUBMIT,
    CommandName.BATCH: Capability.SUBMIT,
    CommandName.BATCHSTATUS: Capability.RUNS,
    CommandName.CAPABILITIES: Capability.STATUS,
    CommandName.SCHEDULES: Capability.RUNS,
    CommandName.SCHEDULE: Capability.RUNS,
    CommandName.SCHEDULEPAUSE: Capability.SUBMIT,
    CommandName.SCHEDULERESUME: Capability.SUBMIT,
    CommandName.RUNNOW: Capability.SUBMIT,
    CommandName.SYSTEMHEALTH: Capability.STATUS,
    CommandName.MODELRESEARCH: Capability.SUBMIT,
    CommandName.EVALUATE: Capability.SUBMIT,
    CommandName.EVALUATIONRESULTS: Capability.USAGE,
    CommandName.FOOTBALLCOVERAGE: Capability.RUNS,
    CommandName.FOOTBALLDATASTATUS: Capability.RUNS,
    CommandName.FOOTBALLRESEARCHSOURCES: Capability.RUNS,
    CommandName.FOOTBALLMISSING: Capability.RUNS,
    CommandName.FOOTBALLMODELS: Capability.RUNS,
    CommandName.MODELTRAIN: Capability.SUBMIT,
    CommandName.BACKTEST: Capability.SUBMIT,
    CommandName.BACKTESTRESULTS: Capability.RUNS,
    CommandName.FOOTBALLRESEARCH: Capability.RUNS,
    CommandName.PREDICTIONAUDIT: Capability.SUBMIT,
    CommandName.FOOTBALL: Capability.RUNS,
    CommandName.LEAGUES: Capability.RUNS,
    CommandName.FIXTURES: Capability.RUNS,
    CommandName.RESULTS: Capability.RUNS,
    CommandName.STANDINGS: Capability.RUNS,
    CommandName.TEAM: Capability.RUNS,
    CommandName.FOOTBALLSYNC: Capability.SUBMIT,
    CommandName.FOOTBALLSOURCES: Capability.RUNS,
    CommandName.FOOTBALLQUALITY: Capability.RUNS,
    CommandName.FOOTBALLDIGEST: Capability.SUBMIT,
    CommandName.CANCEL: Capability.CANCEL,
    CommandName.APPROVALS: Capability.APPROVALS,
    CommandName.APPROVE: Capability.DECIDE,
    CommandName.REJECT: Capability.DECIDE,
    CommandName.ERRORS: Capability.RUNS,
    CommandName.COST: Capability.USAGE,
    CommandName.MODELS: Capability.USAGE,
    CommandName.MODELSTATUS: Capability.USAGE,
    CommandName.QUOTA: Capability.USAGE,
    CommandName.MODELPERFORMANCE: Capability.USAGE,
    CommandName.NOTIFICATIONS: Capability.NOTIFICATIONS,
    CommandName.STYLE: Capability.NOTIFICATIONS,
}


class Command(Contract):
    name: CommandName
    identifier: UUID | None = None
    schedule: str | None = None
    argument: str = ""
    workflow: str | None = None
    payload: Payload | None = None
    delegation: DelegationRequest | None = None
    priority: NotificationPriority | None = None

    limit: int | None = None
    today: bool = False


class InvalidCommand(ValueError):
    pass


def parse(message: str) -> Command | None:
    name, _, arguments = message.strip().partition(" ")
    if not name.startswith("/"):
        return None
    arguments = arguments.strip()
    try:
        command = CommandName(name[1:])
        if command == CommandName.REPORT and not arguments:
            return Command(name=command)
        if command == CommandName.STYLE:
            return Command(name=command, argument=arguments)
        if command in {
            CommandName.SCHEDULE,
            CommandName.SCHEDULEPAUSE,
            CommandName.SCHEDULERESUME,
            CommandName.RUNNOW,
        }:
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", arguments):
                raise InvalidCommand("Geçerli bir zamanlama adı belirtin.")
            return Command(name=command, schedule=arguments)
        if command in {CommandName.MODELTRAIN, CommandName.BACKTEST}:
            if not re.fullmatch(
                r"[a-z][a-z0-9_]{0,31} \d{4}-\d{2}-\d{2} \d{4}-\d{2}-\d{2}", arguments
            ):
                raise InvalidCommand("Bir organizasyon ve iki YYYY-AA-GG tarihi girin.")
            return Command(name=command, argument=arguments)
        if command in {
            CommandName.TEAM,
            CommandName.FIXTURES,
            CommandName.RESULTS,
            CommandName.STANDINGS,
        }:
            if len(arguments) > 80 or any(ord(ch) < 32 for ch in arguments):
                raise InvalidCommand("Takım adı geçersiz.")
            return Command(name=command, argument=arguments)
        if command == CommandName.BATCH:
            if len(arguments) > 4096:
                raise InvalidCommand("En fazla üç iş ve 4096 karakter kullanın.")
            raw = _json(arguments)
            if not isinstance(raw, list) or any(
                not isinstance(item, dict) or set(item) != {"workflow_id", "input"} for item in raw
            ):
                raise InvalidCommand("Kullanım: /batch [{workflow_id, input}, ...]")
            return Command(
                name=command,
                delegation=DelegationRequest.model_validate(
                    {
                        "tasks": [dict(item, idempotency_key="validation") for item in raw],
                    }
                ),
            )
        if command == CommandName.RUN:
            workflow, _, payload = arguments.partition(" ")
            if not workflow or not payload.strip():
                raise InvalidCommand("Kullanım: /run <akış> <JSON nesnesi>")
            validated = StartRun.model_validate(
                {
                    "workflow_id": workflow,
                    "input": _json(payload),
                    "idempotency_key": "validation",
                }
            )
            return Command(name=command, workflow=workflow, payload=validated.input)
        if command in {
            CommandName.TASK,
            CommandName.BATCHSTATUS,
            CommandName.REPORT,
            CommandName.CANCEL,
            CommandName.APPROVE,
            CommandName.REJECT,
        }:
            return Command(name=command, identifier=UUID(arguments))
        if command == CommandName.NOTIFICATIONS and arguments:
            return Command(name=command, priority=NotificationPriority[arguments.upper()])
        if arguments:
            raise InvalidCommand("Bu komut argüman kabul etmiyor.")
        return Command(name=command)
    except InvalidCommand:
        raise
    except (KeyError, ValueError, ValidationError, RecursionError):
        raise InvalidCommand("Komut veya argüman geçersiz. Kullanım için /help yazın.") from None


def _json(value: str) -> object:
    import json

    return json.loads(value)
