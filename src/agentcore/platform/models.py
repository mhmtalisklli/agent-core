from datetime import datetime
from uuid import UUID

from sqlalchemy import DateTime, ForeignKey, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from agentcore.contracts import Payload
from agentcore.persistence.models import Base


class ScheduleRow(Base):
    __tablename__ = "platform_schedules"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    fingerprint: Mapped[str] = mapped_column(String(64))
    paused: Mapped[bool]
    next_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class OccurrenceRow(Base):
    __tablename__ = "platform_occurrences"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    schedule_id: Mapped[str] = mapped_column(ForeignKey("platform_schedules.id"), index=True)
    scheduled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    run_id: Mapped[UUID | None] = mapped_column(ForeignKey("workflow_runs.id"))
    state: Mapped[str] = mapped_column(String(24))
    attempt: Mapped[int]
    ready_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    deadline: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    policy: Mapped[Payload] = mapped_column(JSONB)


class PlatformEventRow(Base):
    __tablename__ = "platform_events"

    key: Mapped[str] = mapped_column(String(160), primary_key=True)
    kind: Mapped[str] = mapped_column(String(48), index=True)
    source: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    data: Mapped[Payload] = mapped_column(JSONB)
    notify: Mapped[bool]
