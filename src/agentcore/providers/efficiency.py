"""Persistent coordination and telemetry for validated, shareable inference."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from json import dumps
from uuid import UUID, uuid4

from sqlalchemy import Integer, cast, func, select, text
from sqlalchemy.orm import Session, sessionmaker

from agentcore.contracts import Payload
from agentcore.platform.events import EventKind, record
from agentcore.platform.models import PlatformEventRow
from agentcore.providers.base import ProviderRequest

CACHE_LIFETIME = timedelta(days=7)
COOLDOWN = timedelta(minutes=15)
FAILURES = 3


def digest(parts: object) -> str:
    return sha256(
        dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def request_identity(
    owner: UUID, request: ProviderRequest, avoid_provider: str | None
) -> str | None:
    if not (
        request.externally_shareable
        and request.evidence_fingerprint
        and request.schema_
        and request.temperature == 0
    ):
        return None
    return digest(
        [
            str(owner),
            request.prompt_version,
            request.purpose,
            request.evidence_fingerprint,
            request.data_class,
            avoid_provider,
            request.model_dump(
                mode="json",
                exclude={
                    "correlation_id",
                    "model",
                    "model_version",
                    "purpose",
                    "evidence_fingerprint",
                    "timeout_seconds",
                    "required_capabilities",
                },
            ),
        ]
    )


def identity_for_model(identity: str, request: ProviderRequest, provider: str) -> str:
    return digest(
        [
            identity,
            provider,
            request.model,
            request.model_version,
            request.context_limit,
            request.output_limit,
        ]
    )


def circuit_identity(request: ProviderRequest, provider: str) -> str:
    return digest(
        [provider, request.model, request.model_version, request.purpose, request.prompt_version]
    )


@contextmanager
def single_flight(sessions: sessionmaker[Session], key: str | None) -> Iterator[bool]:
    if key is None:
        yield True
        return
    number = int.from_bytes(bytes.fromhex(key)[:8], byteorder="big", signed=True)
    with sessions.begin() as db:
        yield bool(
            db.scalar(text("SELECT pg_try_advisory_xact_lock(:number)").bindparams(number=number))
        )


def cached(db: Session, key: str, now: datetime) -> Payload | None:
    row = db.get(PlatformEventRow, f"inference-cache:{key}")
    if row and row.created_at > now - CACHE_LIFETIME:
        content = row.data.get("validated_result")
        return content if isinstance(content, dict) else None
    return None


def save_cache(db: Session, key: str, provider: str, value: Payload, now: datetime) -> None:
    row = db.get(PlatformEventRow, f"inference-cache:{key}")
    if row:
        row.data = {"validated_result": value}
        row.created_at = now
    else:
        record(
            db,
            f"inference-cache:{key}",
            EventKind.INFERENCE_CACHE,
            provider,
            now,
            {"validated_result": value},
        )


def circuit_open_until(db: Session, scope: str, now: datetime) -> datetime | None:
    recent = list(
        db.scalars(
            select(PlatformEventRow)
            .where(
                PlatformEventRow.kind == EventKind.INFERENCE_ATTEMPT,
                PlatformEventRow.created_at >= now - COOLDOWN * 4,
                PlatformEventRow.data["circuit"].astext == scope,
                PlatformEventRow.data["outcome"].astext.in_(
                    ("validated", "invalid_output", "invalid_request")
                ),
            )
            .order_by(PlatformEventRow.created_at.desc(), PlatformEventRow.key.desc())
            .limit(FAILURES)
        )
    )
    if len(recent) < FAILURES or any(item.data["outcome"] == "validated" for item in recent):
        return None
    if recent[0].created_at - recent[-1].created_at > COOLDOWN:
        return None
    return recent[0].created_at + COOLDOWN


def task_usage(db: Session, task: str) -> tuple[int, int]:
    row = PlatformEventRow
    calls, tokens = db.execute(
        select(
            func.count(),
            func.sum(cast(row.data["charged_tokens"].astext, Integer)),
        ).where(
            row.kind == EventKind.INFERENCE_ATTEMPT,
            row.data["task"].astext == task,
            row.data["dispatched"].astext == "true",
        )
    ).one()
    return int(calls), int(tokens or 0)


def decision(
    sessions: sessionmaker[Session],
    event: str,
    purpose: str,
    *,
    provider: str = "router",
    model: str | None = None,
    agent: str | None = None,
    prompt: str | None = None,
    extra: Payload | None = None,
) -> None:
    with sessions.begin() as db:
        record(
            db,
            f"inference-decision:{uuid4()}",
            EventKind.INFERENCE_DECISION,
            provider,
            datetime.now(UTC),
            {
                "decision": event,
                "purpose": purpose,
                "model": model,
                "agent": agent,
                "prompt": prompt,
            }
            | (extra or {}),
        )
