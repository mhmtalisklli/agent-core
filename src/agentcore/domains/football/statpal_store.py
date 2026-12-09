"""Restricted StatPal observations and expiry-scoped maintenance."""

from datetime import datetime
from typing import Any

from sqlalchemy import ColumnElement, DateTime, Index, String, or_, text
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.orm import Mapped, Session, mapped_column

from agentcore.contracts import Payload
from agentcore.persistence.models import Base


class StatPalObservationRow(Base):
    __tablename__ = "statpal_observations"
    __table_args__ = (
        Index("ix_statpal_observations_scope", "scope", "retrieved_at"),
        Index("ix_statpal_observations_retention", "retain_until"),
        {"schema": "football"},
    )

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    work: Mapped[str] = mapped_column(String(64))
    scope: Mapped[str] = mapped_column(String(32))
    competition: Mapped[str | None] = mapped_column(String(32))
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    retain_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    payload: Mapped[Payload] = mapped_column(JSONB)
    summary: Mapped[Payload] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))


def retained(now: datetime) -> ColumnElement[bool]:
    return or_(
        StatPalObservationRow.retain_until.is_(None), StatPalObservationRow.retain_until > now
    )


def preserve(
    db: Session,
    key: str,
    work: str,
    scope: str,
    competition: str | None,
    when: datetime,
    retain_until: datetime | None,
    payload: Payload,
) -> None:
    preserve_many(
        db,
        [
            {
                "key": key,
                "work": work,
                "scope": scope,
                "competition": competition,
                "retrieved_at": when,
                "retain_until": retain_until,
                "payload": payload,
            }
        ],
    )


def preserve_many(db: Session, rows: list[dict[str, Any]]) -> None:
    if rows:
        db.execute(
            insert(StatPalObservationRow)
            .values(rows)
            .on_conflict_do_nothing(index_elements=[StatPalObservationRow.key])
        )


def expire(db: Session) -> int:
    return int(db.scalar(text("SELECT football.expire_statpal_observations()")) or 0)
