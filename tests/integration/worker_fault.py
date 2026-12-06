"""Run a worker in a test subprocess and terminate at one selected boundary."""

import os
import sys
import time
from types import SimpleNamespace

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from agentcore.examples.catalog import load_agents
from agentcore.providers.base import ProviderError, ProviderErrorCode
from agentcore.services import execution
from agentcore.services.execution import AgentExecutor
from agentcore.services.runs import RunService
from agentcore.settings import Settings
from agentcore.workflows.registry import WorkflowRegistry
from agentcore.workflows.worker import Worker


def main():
    settings = Settings(poll_seconds=0.02)
    engines = create_engine(settings.sqlalchemy_url, hide_parameters=True)
    agents = load_agents(settings.agent_config)
    workflows = WorkflowRegistry.load(settings.workflow_config, agents)
    mode, target = sys.argv[1:]
    original = agents.implementation

    def agent(definition):
        if definition.id != target:
            return original(definition)

        async def run(context, data):
            if mode == "during_agent":
                os._exit(71)
            raise ProviderError(ProviderErrorCode.UNAVAILABLE)

        return run

    if mode == "after_result":
        execute = AgentExecutor.execute

        def completed(self, run, node_id, definition, payload):
            result = execute(self, run, node_id, definition, payload)
            if node_id == target:
                os._exit(71)
            return result

        AgentExecutor.execute = completed
    else:
        agents.implementation = agent
        if mode == "retry_delay":
            execution.time = SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: os._exit(71))
    Worker(settings, RunService(sessionmaker(engines), agents, workflows)).run()


if __name__ == "__main__":
    main()
