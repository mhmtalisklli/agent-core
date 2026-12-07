from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from agentcore.persistence.models import Base


class AccountRow(Base):
    __tablename__ = "communication_accounts"
    __table_args__ = (UniqueConstraint("provider", "external_id"),)

    id: Mapped[UUID] = mapped_column(primary_key=True)
    provider: Mapped[str] = mapped_column(String(128))
    external_id: Mapped[str] = mapped_column(String(128))
    cursor: Mapped[str | None] = mapped_column(String(128))
    last_poll_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_delivery_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_send_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class OperatorRow(Base):
    __tablename__ = "communication_operators"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    display_name: Mapped[str] = mapped_column(String(128))
    capabilities: Mapped[list[str]] = mapped_column(JSONB)
    workflows: Mapped[list[str]] = mapped_column(JSONB)
    active: Mapped[bool]


class ConversationRow(Base):
    __tablename__ = "communication_conversations"
    __table_args__ = (UniqueConstraint("account_id", "sender_id", "recipient_id"),)

    id: Mapped[UUID] = mapped_column(primary_key=True)
    account_id: Mapped[UUID] = mapped_column(ForeignKey("communication_accounts.id"))
    operator_id: Mapped[UUID] = mapped_column(ForeignKey("communication_operators.id"))
    sender_id: Mapped[str] = mapped_column(String(128))
    recipient_id: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class PreferenceRow(Base):
    __tablename__ = "communication_preferences"
    __table_args__ = (CheckConstraint("minimum_priority IN (10,20,30,40)"),)

    operator_id: Mapped[UUID] = mapped_column(
        ForeignKey("communication_operators.id"),
        primary_key=True,
    )
    minimum_priority: Mapped[int]
    response_style: Mapped[str | None] = mapped_column(String(12))


class MessageRow(Base):
    __tablename__ = "communication_messages"
    __table_args__ = (
        UniqueConstraint("account_id", "direction", "dedup_key"),
        UniqueConstraint("id"),
        Index(
            "ix_communication_messages_queue",
            "account_id",
            "status",
            "retry_at",
            "sequence",
        ),
        Index("ix_communication_messages_history", "conversation_id", "sequence"),
        CheckConstraint(
            "(direction='inbound' AND status IN ('received','processing','processed','rejected',"
            "'failed')) OR (direction='outbound' AND status IN "
            "('pending','sending','sent','failed',"
            "'delivery_unknown','suppressed'))"
        ),
    )

    sequence: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    id: Mapped[UUID]
    account_id: Mapped[UUID] = mapped_column(ForeignKey("communication_accounts.id"))
    conversation_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("communication_conversations.id")
    )
    correlation_id: Mapped[UUID]
    run_id: Mapped[UUID | None] = mapped_column(ForeignKey("workflow_runs.id"))
    direction: Mapped[str] = mapped_column(String(12))
    status: Mapped[str] = mapped_column(String(24))
    dedup_key: Mapped[str] = mapped_column(String(128))
    required_capability: Mapped[str | None] = mapped_column(String(24))
    interaction_message_id: Mapped[str | None] = mapped_column(String(128))
    external_delivery_id: Mapped[str | None] = mapped_column(String(128))
    content: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    priority: Mapped[int]
    attempts: Mapped[int]
    claim_id: Mapped[UUID | None]
    retry_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class DeliveryRow(Base):
    __tablename__ = "communication_deliveries"

    message_id: Mapped[UUID] = mapped_column(
        ForeignKey("communication_messages.id"), primary_key=True
    )
    number: Mapped[int] = mapped_column(primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    outcome: Mapped[str | None] = mapped_column(String(16))


class ActionRow(Base):
    __tablename__ = "communication_actions"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    operator_id: Mapped[UUID] = mapped_column(ForeignKey("communication_operators.id"))
    conversation_id: Mapped[UUID] = mapped_column(ForeignKey("communication_conversations.id"))
    approval_id: Mapped[UUID] = mapped_column(ForeignKey("approval_requests.id"))
    run_id: Mapped[UUID] = mapped_column(ForeignKey("workflow_runs.id"))
    approved: Mapped[bool]
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ArtifactRow(Base):
    __tablename__ = "communication_artifacts"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    media_type: Mapped[str] = mapped_column(String(128))
    display_name: Mapped[str] = mapped_column(String(128))
    size_bytes: Mapped[int]
    run_id: Mapped[UUID] = mapped_column(ForeignKey("workflow_runs.id"))
    operator_id: Mapped[UUID] = mapped_column(ForeignKey("communication_operators.id"))
    sha256: Mapped[str] = mapped_column(String(64))


class FollowUpRow(Base):
    __tablename__ = "communication_followups"

    conversation_id: Mapped[UUID] = mapped_column(
        ForeignKey("communication_conversations.id"), primary_key=True
    )
    run_id: Mapped[UUID] = mapped_column(ForeignKey("workflow_runs.id"), primary_key=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ConditionWatchRow(Base):
    __tablename__ = "communication_condition_watches"

    conversation_id: Mapped[UUID] = mapped_column(
        ForeignKey("communication_conversations.id"), primary_key=True
    )
    condition: Mapped[str] = mapped_column(String(24), primary_key=True)
    registered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
