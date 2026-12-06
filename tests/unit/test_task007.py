from uuid import uuid4

import pytest

from agentcore.agents.tools import Tool, ToolRegistry
from agentcore.contracts import AgentContext
from agentcore.examples.catalog import ArithmeticInput, ArithmeticOutput, process
from agentcore.master.commands import InvalidCommand, parse
from agentcore.providers.base import ProviderError, ProviderRequest
from agentcore.providers.cloud import CloudProvider
from agentcore.providers.discovery import parse_openrouter


def test_discovery_never_enables_and_rejects_unknown_prices():
    row = {
        "id": "deepseek/deepseek-v4-flash-0731:free",
        "pricing": {"prompt": "0", "completion": 0, "request": "0.000"},
        "supported_parameters": ["tools", "structured_outputs"],
        "context_length": 1000,
    }
    candidate = parse_openrouter({"data": [row]})[0]
    assert candidate.zero_price_candidate and candidate.tools
    assert not candidate.enabled and candidate.account_eligibility == "unverified"
    row["pricing"]["request"] = None
    assert not parse_openrouter({"data": [row]})[0].zero_price_candidate


@pytest.mark.parametrize("classification", ["private", "internal", "secret", "public"])
@pytest.mark.anyio
async def test_blocked_data_never_reaches_transport(classification, tmp_path):
    provider = CloudProvider("openrouter", tmp_path / "missing")

    async def forbidden(*_args, **_kwargs):
        pytest.fail("Blocked data reached eligibility or transport")

    provider.verify_free = forbidden
    with pytest.raises(ProviderError, match="unauthorized"):
        await provider.generate(
            ProviderRequest(
                model="example:free",
                model_version="test",
                prompt_version="v1",
                data_class=classification,
            )
        )


@pytest.mark.parametrize("name", ["deepseek", "bedrock", "huggingface"])
@pytest.mark.anyio
async def test_added_wires_are_hard_blocked_for_paid_inference(name, tmp_path):
    provider = CloudProvider(name, tmp_path / "missing")
    request = ProviderRequest(
        model="example/model" if name != "bedrock" else "us.amazon.ergo-1.0",
        model_version="test",
        prompt_version="v1",
        data_class="synthetic",
    )
    path, payload = provider.wire_request(request)
    assert path.startswith("/") and payload is not None
    with pytest.raises(ProviderError, match="unauthorized"):
        await provider.generate(request)


@pytest.mark.anyio
async def test_tool_permission_precedes_execution():
    registry = ToolRegistry()
    tool = registry.register(
        Tool("sum", "compute:sum", "read_only", ArithmeticInput, ArithmeticOutput, process)
    )
    context = AgentContext(run_id=uuid4(), correlation_id=uuid4(), permissions=frozenset())
    with pytest.raises(PermissionError):
        await tool.call(context, ArithmeticInput(values=(1, 2)))
    permitted = context.model_copy(update={"permissions": frozenset({"compute:sum"})})
    assert (await tool.call(permitted, ArithmeticInput(values=(1, 2)))).total == 3


def test_batch_rejects_model_controls_and_excessive_size():
    with pytest.raises(InvalidCommand):
        parse('/batch [{"workflow_id":"deterministic","input":{},"owner_id":"fake"}]')
    with pytest.raises(InvalidCommand):
        parse("/batch []")
