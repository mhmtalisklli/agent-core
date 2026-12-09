from datetime import UTC, date, datetime
from hashlib import sha256
from typing import Any

from sqlalchemy import BigInteger, Date, DateTime, Integer, String, func, select, text, tuple_
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.sql import ColumnElement, Select

from agentcore.contracts import Payload
from agentcore.domains.football.canonical import reconcile_fields
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.providers import ProviderFault
from agentcore.domains.football.research.store import ResearchStore
from agentcore.persistence.models import Base


class ObservationRow(Base):
    __tablename__ = "observations"
    __table_args__ = {"schema": "football"}

    identity: Mapped[str] = mapped_column(String(64), primary_key=True)
    revision: Mapped[int] = mapped_column(Integer, primary_key=True)
    competition: Mapped[str] = mapped_column(String(64), index=True)
    season: Mapped[str] = mapped_column(String(7), index=True)
    provider: Mapped[str] = mapped_column(String(40))
    fingerprint: Mapped[str] = mapped_column(String(64))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    payload: Mapped[Payload] = mapped_column(JSONB)


class UsageRow(Base):
    __tablename__ = "request_usage"
    __table_args__ = {"schema": "football"}

    provider: Mapped[str] = mapped_column(String(40), primary_key=True)
    day: Mapped[date] = mapped_column(Date, primary_key=True)
    requests: Mapped[int]
    last_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    received_bytes: Mapped[int] = mapped_column(BigInteger, server_default="0")
    held_bytes: Mapped[int] = mapped_column(BigInteger, server_default="0")


def identity(item: Fixture) -> str:
    # One home/away fixture per league season. A different competition format needs a new key.
    return sha256(
        (
            f"{item.competition}:{item.season}:{item.home.id}:{item.away.id}"
            + (f":{item.stage}" if item.stage else "")
        ).encode()
    ).hexdigest()


class FootballRepository:
    def __init__(
        self, sessions: sessionmaker[Session], daily_limit: int = 12, pitch_limit: int = 12_000
    ) -> None:
        self.sessions, self.daily_limit, self.pitch_limit = sessions, daily_limit, pitch_limit

    def reserve(self, provider: str, *, routine_reserve: int = 0) -> None:
        now = datetime.now(UTC)
        limit = min(
            self.daily_limit,
            {"football_charts": 25, "openligadb": 6}.get(provider, self.daily_limit),
        )
        if provider == "pitchapi":
            limit = self.pitch_limit - routine_reserve
        with self.sessions.begin() as db:
            db.execute(text("SELECT pg_advisory_xact_lock(913790421)"))
            row = db.get(UsageRow, (provider, now.date()))
            if row is None:
                db.add(UsageRow(provider=provider, day=now.date(), requests=1, last_at=now))
            elif row.requests >= limit:
                raise ProviderFault("daily_budget_exhausted")
            else:
                row.requests += 1
                row.last_at = now

    def usage(self) -> dict[str, int]:
        now = datetime.now(UTC)
        with self.sessions() as db:
            return {
                row.provider: row.requests
                for row in db.scalars(select(UsageRow).where(UsageRow.day == now.date()))
            }

    @staticmethod
    def current(*conditions: ColumnElement[bool]) -> Select[ObservationRow]:
        latest = (
            select(ObservationRow.identity, func.max(ObservationRow.revision))
            .where(*conditions)
            .group_by(ObservationRow.identity)
        )
        return select(ObservationRow).where(
            tuple_(ObservationRow.identity, ObservationRow.revision).in_(latest)
        )

    def ingest(
        self, fixtures: list[Fixture], *, expected: dict[str, int] | None = None
    ) -> tuple[int, int, int]:
        identities = [identity(item) for item in fixtures]
        if len(set(identities)) != len(identities):
            raise ProviderFault("duplicate_fixture_snapshot")
        if any(item.home.id == item.away.id for item in fixtures):
            raise ProviderFault("same_team_fixture")
        inserted = changed = unchanged = 0
        with self.sessions.begin() as db:
            db.execute(text("SELECT pg_advisory_xact_lock(913790422)"))
            current: dict[str, ObservationRow] = {
                row.identity: row
                for row in db.scalars(self.current(ObservationRow.identity.in_(identities)))
            }
            for key, item in zip(identities, fixtures, strict=True):
                old = current.get(key)
                if expected is not None and (old is None or expected.get(key) != old.revision):
                    unchanged += 1
                    continue
                previous = Fixture.model_validate(old.payload) if old is not None else None
                observed = max(
                    item.source.retrieved_at,
                    item.corroboration.retrieved_at
                    if item.corroboration
                    else item.source.retrieved_at,
                )
                if old is not None and previous is not None:
                    if old.provider != item.source.provider:
                        raise ProviderFault("conflicting_provider_mapping")
                    if observed < old.observed_at:
                        marker = sha256(
                            f"{key}:{observed.isoformat()}:{old.revision}".encode()
                        ).hexdigest()
                        ResearchStore.put(
                            db,
                            f"fixture-stale:{marker}",
                            "fixture_conflict",
                            {
                                "fixture": key,
                                "competition": item.competition,
                                "season": item.season,
                                "reasons": {"observation": "stale_observation"},
                                "source": item.source.model_dump(mode="json"),
                            },
                            datetime.now(UTC),
                        )
                        unchanged += 1
                        continue
                    incoming = item
                    item, conflicts = reconcile_fields(previous, incoming)
                    if conflicts:
                        evidence: Payload = {
                            "fixture": key,
                            "competition": incoming.competition,
                            "season": incoming.season,
                            "reasons": dict(conflicts),
                            "prior": previous.model_dump(
                                mode="json", include=set(conflicts) | {"source", "field_sources"}
                            ),
                            "incoming": incoming.model_dump(
                                mode="json",
                                include=set(conflicts)
                                | {"source", "source_date", "kickoff", "result", "field_sources"},
                            ),
                        }
                        mark = sha256(
                            repr(
                                (
                                    key,
                                    conflicts,
                                    incoming.source_date,
                                    incoming.kickoff,
                                    incoming.result,
                                    incoming.status,
                                )
                            ).encode()
                        ).hexdigest()
                        ResearchStore.put(
                            db, f"fixture-conflict:{mark}", "fixture_conflict", evidence, observed
                        )
                excluded: dict[str, Any] = {
                    "source": {"retrieved_at", "published_at"},
                    "corroboration": {"retrieved_at", "published_at"},
                    "field_sources": {"__all__": {"retrieved_at", "published_at"}},
                }
                serialized = item.model_dump_json(exclude=excluded, exclude_none=False)
                if item.stage is None:
                    serialized = serialized.replace(',"stage":null', "", 1)
                for field in ("regulation", "extra_time", "penalties", "corroboration"):
                    serialized = serialized.replace(f',"{field}":null', "", 1)
                digest = sha256(serialized.encode()).hexdigest()
                if old and old.fingerprint == digest:
                    unchanged += 1
                    continue
                inserted += old is None
                changed += old is not None
                db.add(
                    ObservationRow(
                        identity=key,
                        revision=old.revision + 1 if old else 1,
                        competition=item.competition,
                        season=item.season,
                        provider=item.source.provider,
                        observed_at=observed,
                        fingerprint=digest,
                        payload=item.model_dump(mode="json"),
                    )
                )
        return inserted, changed, unchanged

    def fixtures(
        self, competition: str, season: str, as_of: datetime | None = None
    ) -> list[Fixture]:
        predicates = [ObservationRow.competition == competition, ObservationRow.season == season]
        if as_of is not None:
            predicates.append(ObservationRow.observed_at <= as_of)
        query = self.current(*predicates).order_by(ObservationRow.identity)
        with self.sessions() as db:
            return [Fixture.model_validate(row.payload) for row in db.scalars(query)]

    def corrections(self, competition: str, season: str) -> int:
        with self.sessions() as db:
            return (
                db.scalar(
                    select(func.count())
                    .select_from(ObservationRow)
                    .where(
                        ObservationRow.competition == competition,
                        ObservationRow.season == season,
                        ObservationRow.revision > 1,
                    )
                )
                or 0
            )
