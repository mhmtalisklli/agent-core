import json
from collections.abc import Sequence
from hashlib import sha256
from typing import Literal, get_args
from uuid import UUID

from pydantic import Field, JsonValue, model_validator

from agentcore.communication.contracts import HistoryMessage
from agentcore.contracts import Contract, Payload, finite_json
from agentcore.master.conversation import topic
from agentcore.providers.base import ChatMessage, DataClass, ProviderRequest
from agentcore.providers.router import ModelRouter

Overview = Literal[
    "today", "data", "corners", "models", "football", "match_count", "performance", "eta"
]


class Intent(Contract):
    kind: Literal[
        "conversation",
        "status",
        "agents",
        "workflows",
        "tasks",
        "task",
        "run",
        "report",
        "errors",
        "cost",
        "notifications",
        "overview",
        "clarify",
        "unsupported",
    ]
    topic: Overview | None = None
    identifier: str | None = None
    reference: Literal["recent"] | None = None
    workflow: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{0,63}$")
    input: Payload | None = None
    count: int | None = Field(default=None, strict=True, ge=1, le=20)
    period: Literal["today"] | None = None

    @model_validator(mode="after")
    def arguments(self) -> "Intent":
        arguments = self.model_dump(exclude_none=True)
        extras = set(arguments) - {"kind"}
        allowed = {
            "task": {"identifier", "reference"},
            "overview": {"topic"},
            "report": {"identifier", "reference"},
            "run": {"workflow", "input"},
            "agents": {"count"},
            "cost": {"period"},
        }
        if not extras <= allowed.get(self.kind, set()):
            raise ValueError("Unexpected intent arguments")
        if self.kind in {"task", "report"} and len(extras) != 1:
            raise ValueError("Expected one resource reference")
        if self.kind == "overview" and extras != {"topic"}:
            raise ValueError("Overview requires a topic")
        if self.identifier:
            UUID(self.identifier)
        if self.kind == "run" and extras != {"workflow", "input"}:
            raise ValueError("Expected workflow and input")
        if self.input is not None:
            finite_json(self.input)
        return self


def intent_schema() -> Payload:
    variants: list[JsonValue] = []
    for kind in (
        "conversation",
        "status",
        "agents",
        "workflows",
        "tasks",
        "task",
        "run",
        "report",
        "errors",
        "cost",
        "notifications",
        "overview",
        "clarify",
        "unsupported",
    ):
        options: list[Payload] = [{}]
        if kind == "overview":
            options = [{"topic": {"enum": list(get_args(Overview))}}]
        elif kind in {"task", "report"}:
            options = [
                {"reference": {"const": "recent"}},
                {"identifier": {"type": "string", "format": "uuid"}},
            ]
        elif kind == "agents":
            options.append({"count": {"type": "integer", "minimum": 1, "maximum": 20}})
        elif kind == "cost":
            options.append({"period": {"const": "today"}})
        elif kind == "run":
            options = [
                {
                    "workflow": {"type": "string"},
                    "input": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "values": {"type": "array", "items": {"type": "integer"}},
                            "text": {"type": "string"},
                        },
                    },
                }
            ]
        for fields in options:
            properties: Payload = fields.copy()
            properties["kind"] = {"const": kind}
            variants.append(
                {
                    "type": "object",
                    "properties": properties,
                    "required": ["kind", *fields],
                    "additionalProperties": False,
                }
            )
    return {"oneOf": variants}


class TurkishInterpreter:
    def __init__(self, router: ModelRouter, prompt: str) -> None:
        self.router, self.prompt = router, prompt
        self.prompt_version = f"master-intent-{sha256(prompt.encode()).hexdigest()[:12]}"

    async def interpret(
        self,
        message: str,
        owner: UUID,
        correlation: UUID,
        history: Sequence[HistoryMessage],
    ) -> Intent:
        # Context for operations is resolved from durable run links in the Master Agent.
        references = len({item.run_id for item in history if item.run_id})
        recent_topics = [
            subject.value
            for item in history
            if item.direction == "inbound" and (subject := topic(item.content.text or ""))
        ][-3:]
        request = ProviderRequest(
            data_class=DataClass.PRIVATE,
            model="",
            model_version="",
            prompt_version=self.prompt_version,
            correlation_id=correlation,
            schema_=intent_schema(),
            messages=(
                ChatMessage(role="system", content=self.prompt),
                ChatMessage(
                    role="user",
                    content=f"Recent owned run references: {min(3, references)}\n"
                    f"recent_topics: {', '.join(recent_topics)}\n"
                    f"Current request:\n{message[:850]}",
                ),
            ),
        )
        return await self.router.interpret(
            owner, request, lambda value: Intent.model_validate(value, strict=True)
        )


def interpretation_input(message: str, references: int) -> str:
    return json.dumps(
        {"GÜNCEL": message[:850], "yakın_çalıştırma_sayısı": min(3, references)},
        ensure_ascii=False,
    )
