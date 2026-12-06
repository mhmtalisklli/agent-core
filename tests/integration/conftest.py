import os

import pytest
from alembic import command
from alembic.config import Config
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.conninfo import conninfo_to_dict
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from agentcore.examples.catalog import load_agents
from agentcore.services.runs import RunService
from agentcore.settings import Settings
from agentcore.workflows.registry import WorkflowRegistry


@pytest.fixture(scope="session")
def settings():
    url = os.environ.get("AGENTCORE_TEST_DATABASE_URL")
    if not url:
        pytest.skip("AGENTCORE_TEST_DATABASE_URL is required for PostgreSQL tests")
    parameters = conninfo_to_dict(url)
    if parameters.get("dbname") != "agentcore_test" or parameters.get("user") != "agentcore_test":
        pytest.fail("Use the dedicated agentcore_test database and role")
    with pytest.MonkeyPatch.context() as env:
        env.setenv("AGENTCORE_DATABASE_URL", url)
        env.setenv("AGENTCORE_OPERATOR_TOKEN", "x" * 32)
        env.setenv("AGENTCORE_CHECKPOINT_DATABASE_URL", url)
        command.upgrade(Config("alembic.ini"), "head")
        config = Settings(poll_seconds=0.02)
        with PostgresSaver.from_conn_string(config.checkpoint_dsn) as saver:
            saver.setup()
        command.check(Config("alembic.ini"))
        yield config


@pytest.fixture
def service(settings):
    engine = create_engine(settings.sqlalchemy_url, hide_parameters=True)
    try:
        agents = load_agents(settings.agent_config)
        yield RunService(
            sessionmaker(engine), agents, WorkflowRegistry.load(settings.workflow_config, agents)
        )
    finally:
        engine.dispose()
