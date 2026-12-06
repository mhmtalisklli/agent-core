import asyncio
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import SecretStr, ValidationError

from agentcore.agents.registry import AgentRegistry, process
from agentcore.contracts import AgentContext, AgentInput, RunStatus
from agentcore.providers.base import (
    MockLLMProvider,
    ProviderError,
    ProviderErrorCode,
    ProviderRequest,
)
from agentcore.services.execution import classify
from agentcore.settings import Settings


def test_settings_reject_invalid_token_without_disclosing_value():
    marker = "private-validation-marker"
    with pytest.raises(ValidationError) as captured:
        Settings(database_url="postgresql://localhost/agentcore", operator_token=SecretStr(marker))
    assert marker not in str(captured.value)


def test_timezone_validation():
    with pytest.raises(ValidationError, match="IANA timezone"):
        Settings(
            database_url="postgresql://localhost/agentcore",
            operator_token=SecretStr("x" * 32),
            presentation_timezone="invalid/timezone",
        )


@pytest.mark.parametrize("values", [[], [True], ["3"], [1_000_001]])
def test_invalid_agent_input(values):
    with pytest.raises(ValidationError):
        AgentInput(values=values)


def test_registry_validates_duplicates_and_activation(tmp_path):
    registry = AgentRegistry.load(Path("config/agents/default.toml"))
    assert len(registry.list()) == 3
    assert registry.resolve("processing").permissions == {"compute:sum"}
    config = tmp_path / "agents.toml"
    row = '[[agents]]\nid="processing"\nversion="1.0.0"\nimplementation="processing"\n'
    config.write_text(row * 2)
    with pytest.raises(ValueError, match="Duplicate agent"):
        AgentRegistry.load(config)
    config.write_text(row + "active=false\n")
    with pytest.raises(ValueError, match="inactive"):
        AgentRegistry.load(config).resolve("processing")
    config.write_text(row.replace('implementation="processing"', 'implementation="unknown"'))
    with pytest.raises(ValueError, match="Unknown implementation"):
        AgentRegistry.load(config)


def test_deterministic_processing_and_permission():
    data = AgentInput(values=(1, 2, 3))
    context = AgentContext(run_id=uuid4(), correlation_id=uuid4(), permissions=frozenset())
    with pytest.raises(PermissionError):
        asyncio.run(process(context, data, None))
    permitted = context.model_copy(update={"permissions": frozenset({"compute:sum"})})
    assert asyncio.run(process(permitted, data, None)).model_dump() == {"total": 6, "count": 3}


def test_valid_and_invalid_transitions():
    RunStatus.QUEUED.transition(RunStatus.RUNNING)
    RunStatus.WAITING.transition(RunStatus.QUEUED)
    with pytest.raises(ValueError):
        RunStatus.SUCCEEDED.transition(RunStatus.QUEUED)


def test_mock_provider_usage_and_error_classification():
    request = ProviderRequest(model="test", model_version="v1", prompt="test", prompt_version="v2")
    response = asyncio.run(MockLLMProvider().generate(request))
    assert response.usage.input_tokens is None
    assert response.usage.api_cost_usd == 0
    assert response.usage.prompt_version == "v2"
    assert classify(ProviderError(ProviderErrorCode.UNAVAILABLE)) == ("provider_unavailable", True)
    assert classify(ProviderError(ProviderErrorCode.UNAUTHORIZED)) == (
        "provider_unauthorized",
        False,
    )
