from enum import StrEnum
from uuid import UUID

from pydantic import ValidationError

from agentcore.communication.contracts import Capability, NotificationPriority
from agentcore.contracts import Contract, Payload, StartRun


class CommandName(StrEnum):
    START = "start"
    HELP = "help"
    STATUS = "status"
    AGENTS = "agents"
    WORKFLOWS = "workflows"
    TASKS = "tasks"
    TASK = "task"
    RUN = "run"
    CANCEL = "cancel"
    APPROVALS = "approvals"
    APPROVE = "approve"
    REJECT = "reject"
    ERRORS = "errors"
    COST = "cost"
    NOTIFICATIONS = "notifications"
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
}


class Command(Contract):
    name: CommandName
    identifier: UUID | None = None
    workflow: str | None = None
    payload: Payload | None = None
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
