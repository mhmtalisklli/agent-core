"""Run a synthetic Master Agent walkthrough with a local mock transport."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from uuid import uuid4

from pydantic import SecretStr
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import sessionmaker

from agentcore.communication.contracts import (
    Capability,
    CommunicationAccount,
    MessageContent,
    OperatorBinding,
    OperatorIdentity,
)
from agentcore.communication.engine import CommunicationEngine, provision_operator
from agentcore.communication.mock import MockCommunicationProvider
from agentcore.contracts import RunStatus
from agentcore.examples.catalog import load_agents
from agentcore.master.service import MasterAgent
from agentcore.services.runs import RunService
from agentcore.settings import Settings
from agentcore.workflows.registry import WorkflowRegistry
from agentcore.workflows.worker import Worker


@contextmanager
def application(
    settings: Settings,
    database: Engine,
    provider: MockCommunicationProvider,
) -> Iterator[tuple[RunService, CommunicationEngine]]:
    agents = load_agents(settings.agent_config)
    runs = RunService(
        sessionmaker(database),
        agents,
        WorkflowRegistry.load(
            settings.workflow_config,
            agents,
        ),
    )
    worker = Worker(settings, runs)
    thread = Thread(target=worker.run, name="mock-demo-execution")
    thread.start()
    try:
        if not worker.ready.wait(10):
            raise RuntimeError("Execution worker is unavailable")
        communication = CommunicationEngine(
            database,
            provider,
            MasterAgent(runs, worker.ready.is_set),
            send_interval=timedelta(0),
        )
        with communication.start():
            yield runs, communication
    finally:
        worker.stop.set()
        thread.join()


def pump(engine: CommunicationEngine) -> None:
    engine.poll()
    while engine.process_next():
        pass
    engine.project_notifications()
    while engine.deliver_next():
        pass


def wait_for_run(runs: RunService, run_id, state: RunStatus) -> None:
    deadline = monotonic() + 10
    while monotonic() < deadline:
        run = runs.get(run_id)
        if run.status == state:
            return
        if run.status in {RunStatus.FAILED, RunStatus.REJECTED, RunStatus.CANCELLED}:
            raise RuntimeError("Workflow ended before reaching the expected state")
        sleep(0.02)
    raise RuntimeError("Workflow did not reach expected state before deadline")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--owner-env", type=Path, default=Path(".agentcore/postgres.env"))
    args = parser.parse_args()
    settings = Settings()  # type: ignore[call-arg]
    owner_url = next(
        line.partition("=")[2]
        for line in args.owner_env.read_text().splitlines()
        if line.startswith("AGENTCORE_DATABASE_URL=")
    )
    owner_settings = settings.model_copy(update={"database_url": SecretStr(owner_url)})
    owner_database = create_engine(owner_settings.sqlalchemy_url, hide_parameters=True)
    database = create_engine(settings.sqlalchemy_url, pool_pre_ping=True, hide_parameters=True)
    account = CommunicationAccount(provider="mock", external_id=uuid4().hex)
    operator = OperatorIdentity(
        display_name="Synthetic Owner",
        capabilities=frozenset(Capability),
        workflows=frozenset({"deterministic", "approval"}),
    )
    binding = OperatorBinding(
        account_id=account.id,
        operator_id=operator.id,
        sender_id="mock-user",
        recipient_id="mock-private-chat",
    )
    try:
        provision_operator(sessionmaker(owner_database), account, operator, binding)
    finally:
        owner_database.dispose()

    provider = MockCommunicationProvider(account)

    def send(text: str, external_id: str | None = None):
        return provider.inject(
            binding.sender_id,
            binding.recipient_id,
            MessageContent(text=text),
            external_id=external_id,
        )

    try:
        with application(settings, database, provider) as (runs, engine):
            for command in ("/start", "/status", "/agents", "/workflows"):
                send(command)
            first = send('/run deterministic {"values":[1,2,4]}')
            pump(engine)
            (arithmetic,) = runs.owned_runs(operator.id)
            wait_for_run(runs, arithmetic.id, RunStatus.SUCCEEDED)
            send(f"/task {arithmetic.id}")
            pump(engine)
            send('/run approval {"values":[1,2,4]}')
            pump(engine)
            approval_run = next(
                run for run in runs.owned_runs(operator.id) if run.workflow_id == "approval"
            )
            wait_for_run(runs, approval_run.id, RunStatus.WAITING)
            pump(engine)
            prompt = next(message for message in provider.delivered if message.content.actions)
            approval_button = next(
                button for button in prompt.content.actions if button.label == "Onayla"
            )
            provider.inject(
                binding.sender_id,
                binding.recipient_id,
                MessageContent(action_id=approval_button.id),
            )
            pump(engine)
            wait_for_run(runs, approval_run.id, RunStatus.SUCCEEDED)
            pump(engine)
            assert (
                runs.get(arithmetic.id).output
                == runs.get(approval_run.id).output
                == {
                    "total": 7,
                    "count": 3,
                }
            )
            send("/cost")
            assert engine.poll() == 1 and engine.process_next()
            delivered_before_restart = len(provider.delivered)

        with application(settings, database, provider) as (runs, engine):
            assert engine.deliver_next()
            assert len(provider.delivered) == delivered_before_restart + 1
            send('/run deterministic {"values":[1,2,4]}', external_id=first.external_id)
            provider.inject("unauthorized", binding.recipient_id, MessageContent(text="/tasks"))
            pump(engine)
            assert len(runs.owned_runs(operator.id)) == 2
            assert len(provider.delivered) == delivered_before_restart + 1
            print("Restart recovered pending /cost reply.")
            print("Duplicate update left exactly two runs. Unknown sender received no reply.")
            print("Verified arithmetic and approval outputs: total=7, count=3.")
            for message in provider.delivered:
                print(message.content.text)
    finally:
        database.dispose()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, StopIteration):
        raise SystemExit(
            "Mock demo failed. Check the local database setup and runtime roles."
        ) from None
