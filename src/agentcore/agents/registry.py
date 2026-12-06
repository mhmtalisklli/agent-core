from __future__ import annotations

import tomllib
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path

from pydantic import TypeAdapter

from agentcore.contracts import AgentContext, AgentDefinition, AgentInput, AgentOutput

Agent = Callable[
    [AgentContext, AgentInput, AgentOutput | None], Awaitable[AgentInput | AgentOutput]
]


async def validate_input(
    context: AgentContext, data: AgentInput, previous: AgentOutput | None
) -> AgentInput:
    return AgentInput.model_validate(data.model_dump())


async def process(
    context: AgentContext, data: AgentInput, previous: AgentOutput | None
) -> AgentOutput:
    context.require("compute:sum")
    return AgentOutput(total=sum(data.values), count=len(data.values))


async def validate_result(
    context: AgentContext, data: AgentInput, previous: AgentOutput | None
) -> AgentOutput:
    if previous is None or previous.count != len(data.values) or previous.total != sum(data.values):
        raise ValueError("Result failed validation")
    return previous


class AgentRegistry:
    def __init__(
        self, definitions: Iterable[AgentDefinition], implementations: dict[str, Agent]
    ) -> None:
        self._definitions: dict[str, AgentDefinition] = {}
        self._implementations = implementations.copy()
        for definition in definitions:
            if definition.id in self._definitions:
                raise ValueError(f"Duplicate agent ID: {definition.id}")
            self.implementation(definition)
            self._definitions[definition.id] = definition

    @classmethod
    def load(cls, path: Path) -> AgentRegistry:
        with path.open("rb") as stream:
            config = tomllib.load(stream)
        if set(config) != {"agents"}:
            raise ValueError("Agent configuration must contain an agents array")
        definitions = TypeAdapter(list[AgentDefinition]).validate_python(config["agents"])
        return cls(
            definitions,
            {
                "input_validation": validate_input,
                "processing": process,
                "result_validation": validate_result,
            },
        )

    def list(self) -> list[AgentDefinition]:
        return list(self._definitions.values())

    def resolve(self, agent_id: str) -> AgentDefinition:
        definition = self._definitions[agent_id]
        if not definition.active:
            raise ValueError(f"Agent is inactive: {agent_id}")
        return definition

    def implementation(self, definition: AgentDefinition) -> Agent:
        try:
            return self._implementations[definition.implementation]
        except KeyError:
            raise ValueError(f"Unknown implementation for agent {definition.id}") from None
