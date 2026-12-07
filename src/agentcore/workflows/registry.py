from __future__ import annotations

import tomllib
from collections.abc import Callable
from pathlib import Path

from pydantic import TypeAdapter

from agentcore.agents.registry import AgentRegistry
from agentcore.contracts import Payload, WorkflowDefinition, WorkflowNode

type Router = Callable[[Payload], str]


def output_present(output: Payload) -> str:
    return "present" if output else "empty"


class WorkflowRegistry:
    def __init__(
        self,
        definitions: list[WorkflowDefinition],
        agents: AgentRegistry,
        routers: dict[str, Router] | None = None,
    ) -> None:
        self.routers = {"output_present@1": output_present} if routers is None else routers.copy()
        self.definitions: dict[tuple[str, str], WorkflowDefinition] = {}
        for definition in definitions:
            key = definition.id, definition.version
            if key in self.definitions:
                raise ValueError(
                    f"Duplicate workflow version: {definition.id}@{definition.version}"
                )
            self.validate(definition)
            for node in definition.nodes:
                if node.kind == "agent":
                    try:
                        agents.resolve(node.agent or "", node.agent_version or "")
                    except KeyError:
                        raise ValueError(f"Unknown agent version for node: {node.id}") from None
            self.definitions[key] = definition

    @classmethod
    def load(
        cls, path: Path, agents: AgentRegistry, extension: tuple[Path, ...] = ()
    ) -> WorkflowRegistry:
        with path.open("rb") as stream:
            config = tomllib.load(stream)
        if set(config) != {"workflows"}:
            raise ValueError("Workflow configuration must contain a workflows array")
        definitions = TypeAdapter(list[WorkflowDefinition]).validate_python(config["workflows"])
        for path_extension in extension:
            with path_extension.open("rb") as stream:
                definitions.extend(
                    TypeAdapter(list[WorkflowDefinition]).validate_python(
                        tomllib.load(stream)["workflows"]
                    )
                )
        return cls(definitions, agents)

    def resolve(self, identifier: str, version: str | None) -> WorkflowDefinition:
        if version is not None:
            definition = self.definitions[identifier, version]
            if definition.active:
                return definition
            raise KeyError(identifier, version)
        active = [
            item for item in self.definitions.values() if item.id == identifier and item.active
        ]
        if not active:
            raise KeyError(identifier)
        return max(active, key=lambda item: tuple(map(int, item.version.split("."))))

    def validate(self, definition: WorkflowDefinition) -> None:
        nodes = {node.id: node for node in definition.nodes}
        if len(nodes) != len(definition.nodes) or definition.entrypoint not in nodes:
            raise ValueError("Duplicate node ID or unknown workflow entrypoint")
        if sum(node.kind == "approval" for node in nodes.values()) > 1:
            raise ValueError("Only one approval node is supported per workflow")
        for node in nodes.values():
            self._validate_node(node, nodes)
        visited: set[str] = set()
        visiting: set[str] = set()
        checked: set[tuple[str, bool]] = set()

        def visit(node_id: str, has_output: bool) -> None:
            if node_id in visiting:
                raise ValueError("Workflow cycles are not supported")
            if (node_id, has_output) in checked:
                return
            visiting.add(node_id)
            visited.add(node_id)
            node = nodes[node_id]
            if node.kind == "agent" and not has_output:
                if (not node.mapping and node.source == "previous") or any(
                    v.split(".")[0] == "previous" for v in node.mapping.values()
                ):
                    raise ValueError("Node references a previous output before an agent runs")
            for target in (node.next,) if node.next else node.routes.values():
                visit(target, has_output or node.kind == "agent")
            visiting.remove(node_id)
            checked.add((node_id, has_output))

        visit(definition.entrypoint, False)
        if visited != nodes.keys():
            raise ValueError("Workflow contains unreachable nodes")

    def _validate_node(self, node: WorkflowNode, nodes: dict[str, WorkflowNode]) -> None:
        if sum((node.terminal, node.next is not None, node.router is not None)) != 1:
            raise ValueError("Node must have exactly one transition or be terminal")
        if node.router is not None and node.router not in self.routers:
            raise ValueError("Unknown workflow router")
        if bool(node.routes) != (node.router is not None):
            raise ValueError("Router requires named route targets")
        targets = list(node.routes.values()) + ([node.next] if node.next is not None else [])
        if any(target not in nodes for target in targets):
            raise ValueError("Unknown workflow edge target")
        if node.kind == "approval":
            if not node.next or node.agent or node.agent_version or node.mapping:
                raise ValueError("Approval node requires a next edge and no agent")
        elif not (node.agent and node.agent_version):
            raise ValueError("Agent node requires a pinned agent reference")
        for reference in node.mapping.values():
            root, _, path = reference.partition(".")
            if root not in {"run", "previous"} or ("." in reference and not all(path.split("."))):
                raise ValueError("Invalid workflow input mapping")
