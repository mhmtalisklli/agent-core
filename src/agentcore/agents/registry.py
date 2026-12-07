from __future__ import annotations

import tomllib
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from agentcore.contracts import AgentContext, AgentDefinition, Payload, finite_json

type Agent = Callable[[AgentContext, Payload], Awaitable[BaseModel | Payload]]


class SchemaRegistry:
    def __init__(self, schemas: Iterable[tuple[str, type[BaseModel]]] = ()) -> None:
        self._schemas: dict[str, type[BaseModel]] = {}
        for identifier, schema in schemas:
            self.register(identifier, schema)

    def register(self, identifier: str, schema: type[BaseModel]) -> None:
        if identifier in self._schemas:
            raise ValueError(f"Duplicate schema: {identifier}")
        if schema.model_json_schema().get("type") != "object":
            raise ValueError(f"Schema must describe an object: {identifier}")
        self._schemas[identifier] = schema

    def resolve(self, identifier: str) -> type[BaseModel]:
        try:
            return self._schemas[identifier]
        except KeyError:
            raise ValueError(f"Unknown schema: {identifier}") from None

    def validate(self, identifier: str, data: BaseModel | Payload) -> Payload:
        schema = self.resolve(identifier)
        raw = data.model_dump() if isinstance(data, BaseModel) else data
        return finite_json(schema.model_validate(raw).model_dump(mode="json"))


def typed_agent[T: BaseModel, R: BaseModel](
    schema: type[T], agent: Callable[[AgentContext, T], Awaitable[R]]
) -> Agent:
    async def invoke(context: AgentContext, data: Payload) -> R:
        return await agent(context, schema.model_validate(data))

    return invoke


class AgentRegistry:
    def __init__(
        self,
        definitions: Iterable[AgentDefinition],
        implementations: dict[tuple[str, str], Agent],
        schemas: SchemaRegistry,
    ) -> None:
        self._definitions: dict[tuple[str, str], AgentDefinition] = {}
        self._implementations = implementations.copy()
        self.schemas = schemas
        for definition in definitions:
            key = (definition.id, definition.version)
            if key in self._definitions:
                raise ValueError(f"Duplicate agent version: {definition.id}@{definition.version}")
            self.verify(definition)
            self._definitions[key] = definition

    @classmethod
    def load(
        cls,
        path: Path,
        implementations: dict[tuple[str, str], Agent],
        schemas: SchemaRegistry,
        extension: tuple[Path, ...] = (),
    ) -> AgentRegistry:
        with path.open("rb") as stream:
            config = tomllib.load(stream)
        if set(config) != {"agents"}:
            raise ValueError("Agent configuration must contain an agents array")
        definitions = TypeAdapter(list[AgentDefinition]).validate_python(config["agents"])
        for path_extension in extension:
            with path_extension.open("rb") as stream:
                definitions.extend(
                    TypeAdapter(list[AgentDefinition]).validate_python(
                        tomllib.load(stream)["agents"]
                    )
                )
        return cls(definitions, implementations, schemas)

    def list(self) -> list[AgentDefinition]:
        return list(self._definitions.values())

    def resolve(self, agent_id: str, version: str = "1.0.0") -> AgentDefinition:
        return self._definitions[agent_id, version]

    def verify(self, definition: AgentDefinition) -> None:
        self.implementation(definition)
        self.schemas.resolve(definition.input_schema)
        self.schemas.resolve(definition.output_schema)

    def implementation(self, definition: AgentDefinition) -> Agent:
        try:
            return self._implementations[
                definition.implementation, definition.implementation_version
            ]
        except KeyError:
            raise ValueError(f"Unknown implementation version for {definition.id}") from None
