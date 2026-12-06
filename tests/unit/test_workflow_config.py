from pathlib import Path

import pytest

from agentcore.contracts import WorkflowDefinition, WorkflowNode
from agentcore.examples.catalog import load_agents
from agentcore.workflows.registry import WorkflowRegistry


def node(name, target=None, **kwargs):
    return WorkflowNode(
        id=name,
        agent="document_input",
        agent_version="1.0.0",
        next=target,
        terminal=target is None,
        source="run",
        **kwargs,
    )


@pytest.mark.parametrize(
    "nodes,match",
    [
        ([node("start"), node("start")], "Duplicate"),
        ([node("start", "unknown")], "edge target"),
        ([node("start"), node("unused")], "unreachable"),
        ([node("start", "other"), node("other", "start")], "cycles"),
    ],
)
def test_invalid_workflow_topologies(nodes, match):
    definition = WorkflowDefinition(id="dynamic", version="1.0.0", entrypoint="start", nodes=nodes)
    with pytest.raises(ValueError, match=match):
        WorkflowRegistry([definition], load_agents(Path("config/agents/default.toml")))


def test_resolves_active_workflow_version():
    original = WorkflowDefinition(
        id="dynamic",
        version="1.0.0",
        entrypoint="start",
        nodes=(node("start"),),
    )
    newer = original.model_copy(update={"version": "1.10.0"})
    inactive = original.model_copy(update={"version": "2.0.0", "active": False})
    registry = WorkflowRegistry(
        [original, newer, inactive],
        load_agents(Path("config/agents/default.toml")),
    )
    assert registry.resolve("dynamic", None) == newer
    assert registry.resolve("dynamic", "1.0.0") == original
    with pytest.raises(KeyError):
        registry.resolve("dynamic", "2.0.0")


def test_agent_config_versions_and_unknown_schema(tmp_path):
    path = tmp_path / "agents.toml"
    config = """[[agents]]
id = "example"
version = "1.0.0"
implementation = "document_normalize"
input_schema = "document.input@1"
output_schema = "document.input@1"
"""
    path.write_text(config + config.replace('version = "1.0.0"', 'version = "2.0.0"'))
    registry = load_agents(path)
    assert registry.resolve("example", "2.0.0").version == "2.0.0"
    path.write_text(config.replace("@1", "@9"))
    with pytest.raises(ValueError, match="Unknown schema"):
        load_agents(path)
