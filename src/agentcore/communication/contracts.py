from __future__ import annotations

from datetime import UTC, datetime
from enum import IntEnum, StrEnum
from typing import Annotated, Literal, Protocol
from uuid import UUID, uuid4

from pydantic import Field, StringConstraints, model_validator

from agentcore.contracts import Contract

type ExternalID = Annotated[str, StringConstraints(min_length=1, max_length=128)]


class Capability(StrEnum):
    STATUS = "status"
    AGENTS = "agents"
    RUNS = "runs"
    SUBMIT = "submit"
    CANCEL = "cancel"
    APPROVALS = "approvals"
    DECIDE = "decide"
    USAGE = "usage"
    NOTIFICATIONS = "notifications"


class ResponseStyle(StrEnum):
    CONCISE = "concise"
    BALANCED = "balanced"
    DETAILED = "detailed"


class NotificationPriority(IntEnum):
    LOW = 10
    NORMAL = 20
    HIGH = 30
    CRITICAL = 40


class Direction(StrEnum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"


class DeliveryStatus(StrEnum):
    PENDING = "pending"
    SENDING = "sending"
    SENT = "sent"
    FAILED = "failed"
    UNKNOWN = "delivery_unknown"
    SUPPRESSED = "suppressed"


class InboxStatus(StrEnum):
    RECEIVED = "received"
    PROCESSING = "processing"
    PROCESSED = "processed"
    REJECTED = "rejected"
    FAILED = "failed"


class DeliveryOutcome(StrEnum):
    ACCEPTED = "accepted"
    TEMPORARY = "temporary"
    PERMANENT = "permanent"
    AMBIGUOUS = "ambiguous"


class CommunicationAccount(Contract):
    id: UUID = Field(default_factory=uuid4)
    provider: ExternalID
    external_id: ExternalID


class OperatorIdentity(Contract):
    id: UUID = Field(default_factory=uuid4)
    display_name: str = Field(min_length=1, max_length=128)
    capabilities: frozenset[Capability] = frozenset()
    workflows: frozenset[str] = frozenset()
    active: bool = True


class OperatorBinding(Contract):
    account_id: UUID
    operator_id: UUID
    sender_id: ExternalID
    recipient_id: ExternalID
    private: Literal[True] = True


class Conversation(Contract):
    id: UUID
    operator_id: UUID
    account_id: UUID
    created_at: datetime


class ArtifactReference(Contract):
    id: UUID
    media_type: str = Field(min_length=1, max_length=128)
    display_name: str = Field(pattern=r"^[^/\\\x00-\x1f]{1,128}$")
    size_bytes: int = Field(ge=0)
    run_id: UUID
    operator_id: UUID


class InteractiveAction(Contract):
    id: UUID
    operator_id: UUID
    conversation_id: UUID
    approval_id: UUID
    run_id: UUID
    approved: bool
    expires_at: datetime


class ActionButton(Contract):
    id: UUID
    label: str = Field(min_length=1, max_length=32)


class MessageContent(Contract):
    text: str | None = Field(default=None, min_length=1, max_length=4000)
    read_scopes: tuple[Capability, ...] = ()
    read_tools: tuple[str, ...] = ()
    action_id: UUID | None = None
    actions: tuple[ActionButton, ...] = Field(default=(), max_length=2)
    artifacts: tuple[ArtifactReference, ...] = Field(default=(), max_length=4)

    @model_validator(mode="after")
    def present(self) -> MessageContent:
        if not (self.text or self.action_id or self.artifacts or self.actions):
            raise ValueError("Empty message")
        return self


class InboundMessage(Contract):
    account_id: UUID
    external_id: ExternalID
    cursor: ExternalID
    sender_id: ExternalID
    recipient_id: ExternalID
    private: bool
    received_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    content: MessageContent | None = None
    receipt_id: ExternalID | None = None
    source_message_id: ExternalID | None = None
    direction: Literal[Direction.INBOUND] = Direction.INBOUND


class OutboundMessage(Contract):
    id: UUID
    account_id: UUID
    conversation_id: UUID
    correlation_id: UUID
    recipient_id: ExternalID
    created_at: datetime
    content: MessageContent
    dismiss_message_id: ExternalID | None = None
    direction: Literal[Direction.OUTBOUND] = Direction.OUTBOUND


class MessageDeliveryResult(Contract):
    outcome: DeliveryOutcome
    external_id: ExternalID | None = None
    retry_after_seconds: float | None = Field(default=None, ge=0, le=86400)


class DeliveryAttempt(Contract):
    message_id: UUID
    number: int
    started_at: datetime
    finished_at: datetime | None = None
    outcome: DeliveryOutcome | None = None


class NotificationIntent(Contract):
    event_key: str = Field(min_length=1, max_length=128)
    conversation_id: UUID
    correlation_id: UUID
    priority: NotificationPriority
    content: MessageContent
    run_id: UUID | None = None
    required_capability: Capability | None = None
    dismiss_message_id: ExternalID | None = None


class HistoryMessage(Contract):
    required_capability: Capability | None = None
    id: int
    direction: Direction
    correlation_id: UUID
    created_at: datetime
    content: MessageContent
    run_id: UUID | None = None


class CommunicationProvider(Protocol):
    account: CommunicationAccount

    def receive(self, cursor: str | None, limit: int) -> list[InboundMessage]: ...

    def deliver(self, message: OutboundMessage) -> MessageDeliveryResult: ...
