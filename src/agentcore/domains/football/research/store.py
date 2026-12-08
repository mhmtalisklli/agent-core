"""Append-only, content-addressed football research evidence."""

from datetime import datetime

from sqlalchemy import DateTime, Index, String, select
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.orm import Mapped, Session, mapped_column, sessionmaker

from agentcore.contracts import Payload
from agentcore.persistence.models import Base


class ResearchRow(Base):
    __tablename__ = "research"
    __table_args__ = (
        Index("ix_research_kind_created_at", "kind", "created_at"),
        {"schema": "football"},
    )

    key: Mapped[str] = mapped_column(String(160), primary_key=True)
    kind: Mapped[str] = mapped_column(String(32), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    data: Mapped[Payload] = mapped_column(JSONB)


class ResearchStore:
    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self.sessions = sessions

    @staticmethod
    def put(db: Session, key: str, kind: str, data: Payload, now: datetime) -> None:
        db.execute(
            insert(ResearchRow)
            .values(key=key, kind=kind, data=data, created_at=now)
            .on_conflict_do_nothing(index_elements=[ResearchRow.key])
        )

    def latest(self, kind: str, limit: int = 1) -> list[Payload]:
        with self.sessions() as db:
            return [
                row.data
                for row in db.scalars(
                    select(ResearchRow)
                    .where(ResearchRow.kind == kind)
                    .order_by(ResearchRow.created_at.desc(), ResearchRow.key)
                    .limit(limit)
                )
            ]
