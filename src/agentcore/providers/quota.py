"""Observe provider-enforced free capacity without storing response bodies or secrets."""

from __future__ import annotations

import re
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, JsonValue, ValidationError
from sqlalchemy import String, case, cast, func, literal, select
from sqlalchemy.orm import Session

from agentcore.contracts import Contract, Payload
from agentcore.persistence.models import ModelCallRow
from agentcore.platform.events import EventKind
from agentcore.platform.models import PlatformEventRow

OPENROUTER_RPM = 20
OPENROUTER_RPD = 50
PACIFIC = ZoneInfo("America/Los_Angeles")


@dataclass
class HttpAttempt:
    inference: int = 0
    metadata: int = 0
    eligibility: str | None = None
    quota: Payload = field(default_factory=dict)


http_attempt: ContextVar[HttpAttempt | None] = ContextVar("http_attempt", default=None)


class Window(Contract):
    unit: Literal["requests", "tokens"]
    window: Literal["day", "minute"]
    scope: Literal["organization_model", "project", "project_model"]
    limit: int | None = None
    remaining: int | None = None
    reset_at: AwareDatetime | None = None


def windows(quota: Payload) -> list[Window]:
    items = quota.get("limits")
    result = []
    for data in items if isinstance(items, list) else ():
        try:
            result.append(Window.model_validate(data))
        except ValidationError:
            continue
    return result


def integer(value: object) -> int | None:
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= 12:
        return int(value)
    return None


def seconds(value: str) -> float | None:
    match = re.fullmatch(r"(?:(\d{1,2})h)?(?:(\d{1,4})m)?(?:(\d{1,6}(?:\.\d{1,6})?)s)?", value)
    if match and any(match.groups()):
        h, m, s = match.groups()
        return int(h or 0) * 3600 + int(m or 0) * 60 + float(s or 0)
    return integer(value)


def pacific_day_end(now: datetime) -> datetime:
    next_day = now.astimezone(PACIFIC).date() + timedelta(days=1)
    return datetime.combine(next_day, datetime.min.time(), PACIFIC).astimezone(UTC)


def observe(
    provider: str, headers: Mapping[str, str], status: int, body: Any, now: datetime
) -> Payload:
    result: Payload = {"status": status, "at": now.isoformat()}
    limits: list[JsonValue] = []
    delay = seconds(headers.get("retry-after", "")) if status == 429 else None
    if provider == "groq":
        # On Groq, the documented request headers are RPD and the token headers TPM.
        for kind, window in (("requests", "day"), ("tokens", "minute")):
            limit = integer(headers.get(f"x-ratelimit-limit-{kind}"))
            remaining = integer(headers.get(f"x-ratelimit-remaining-{kind}"))
            reset = seconds(headers.get(f"x-ratelimit-reset-{kind}", ""))
            item: Payload = {"unit": kind, "window": window, "scope": "organization_model"}
            if limit is not None:
                item["limit"] = limit
            if remaining is not None:
                item["remaining"] = remaining
            if reset is not None and reset <= 86400:
                item["reset_at"] = (now + timedelta(seconds=reset)).isoformat()
            if len(item) > 3:
                limits.append(item)
    if provider == "gemini" and status == 429 and isinstance(body, dict):
        error = body.get("error")
        details = error.get("details") if isinstance(error, dict) else None
        for detail in details if isinstance(details, list) else ():
            if not isinstance(detail, dict):
                continue
            if detail.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
                info = detail.get("retryDelay")
                if isinstance(info, str) and (retry := seconds(info)) is not None:
                    delay = max(delay or 0, retry)
            if detail.get("@type") != "type.googleapis.com/google.rpc.QuotaFailure":
                continue
            failures = detail.get("violations")
            for item in failures if isinstance(failures, list) else ():
                if not isinstance(item, dict):
                    continue
                identifier = item.get("quotaId")
                if not isinstance(identifier, str) or not identifier.endswith("-FreeTier"):
                    continue
                google_window = (
                    "day"
                    if "PerDay" in identifier
                    else "minute"
                    if "PerMinute" in identifier
                    else None
                )
                if google_window is None:
                    continue
                cap = item.get("quotaValue")
                count = cap if type(cap) is int and cap >= 0 else integer(cap)
                reset_at = (
                    pacific_day_end(now) if google_window == "day" else now + timedelta(seconds=60)
                )
                limits.append(
                    {
                        "unit": "tokens" if "Tokens" in identifier else "requests",
                        "window": google_window,
                        "scope": "project_model" if "PerModel" in identifier else "project",
                        "limit": count,
                        "remaining": 0,
                        "reset_at": reset_at.isoformat(),
                    }
                )
    if limits:
        result["limits"] = limits
    if status == 429:
        result["retry_at"] = (now + timedelta(seconds=max(1, min(delay or 60, 86400)))).isoformat()
    if status == 404:
        result["model_retry_at"] = (now + timedelta(minutes=15)).isoformat()
    return result


def moment(value: Any) -> datetime | None:
    if isinstance(value, str):
        try:
            result = datetime.fromisoformat(value)
            return result if result.tzinfo else None
        except ValueError:
            return None
    return None


def observations(db: Session, provider: str, now: datetime) -> list[PlatformEventRow]:
    return list(
        db.scalars(
            select(PlatformEventRow)
            .where(
                PlatformEventRow.kind == EventKind.MODEL_HTTP,
                PlatformEventRow.source == provider,
                PlatformEventRow.created_at >= now - timedelta(days=1, minutes=1),
            )
            .order_by(PlatformEventRow.created_at.desc())
        )
    )


def capacity(
    db: Session,
    provider: str,
    model: str,
    now: datetime,
    tokens: int,
    *,
    background: bool,
) -> bool:
    unexpected_charge = db.scalar(
        select(PlatformEventRow.key)
        .where(
            PlatformEventRow.kind == EventKind.MODEL_HTTP,
            PlatformEventRow.source == provider,
            PlatformEventRow.data["quota"]["provider_confirmed_zero_cost"].astext == "false",
        )
        .limit(1)
    )
    if unexpected_charge:
        return False
    checked_without_inference = (
        select(PlatformEventRow.key)
        .where(
            PlatformEventRow.key == literal("model-http:") + cast(ModelCallRow.id, String),
            PlatformEventRow.data["inference"].astext == "0",
        )
        .exists()
    )
    calls = select(ModelCallRow).where(
        ModelCallRow.provider == provider, ~checked_without_inference
    )
    if provider == "openrouter":
        for window, limit in (
            (timedelta(minutes=1), OPENROUTER_RPM),
            (timedelta(days=1), OPENROUTER_RPD),
        ):
            active = calls.where(ModelCallRow.created_at > now - window)
            count = db.scalar(select(func.count()).select_from(active.subquery())) or 0
            # Reserve only a small fraction of verified shared capacity for foreground work.
            if count >= limit - (max(1, limit // 10) if background else 0):
                return False
    checked: set[tuple[str, str, str]] = set()
    for row in observations(db, provider, now):
        same_model = row.data.get("model") == model
        quota = row.data.get("quota")
        if not isinstance(quota, dict):
            continue
        retry = moment(quota.get("retry_at"))
        if retry and retry > now and (same_model or provider == "openrouter"):
            return False
        model_retry = moment(quota.get("model_retry_at"))
        if same_model and model_retry and model_retry > now:
            return False
        for data in windows(quota):
            scope = data.scope
            if not (same_model or scope == "project"):
                continue
            key = (scope, data.window, data.unit)
            if key in checked:
                continue
            checked.add(key)
            reset, remaining = data.reset_at, data.remaining
            since = row.created_at
            if (
                provider == "gemini"
                and data.window == "day"
                and data.limit is not None
                and reset
                and reset <= now < pacific_day_end(reset)
            ):
                # QuotaFailure is a measured limit for this project/model. Track consumption
                # from the new Pacific day even before the next quota failure.
                remaining, since, reset = data.limit, reset, pacific_day_end(reset)
            if not reset or reset <= now or remaining is None:
                continue
            after = calls.where(
                (ModelCallRow.created_at >= since)
                | (ModelCallRow.outcome == "reserved")
                & (ModelCallRow.created_at > now - timedelta(minutes=1))
            )
            if scope != "project":
                after = after.where(ModelCallRow.model == model)
            pending = after.subquery()
            token_window = data.unit == "tokens"
            charged_tokens = case(
                (
                    pending.c.input_tokens.is_not(None) & pending.c.output_tokens.is_not(None),
                    pending.c.input_tokens + pending.c.output_tokens,
                ),
                else_=pending.c.reserved_tokens,
            )
            spent = (
                db.scalar(
                    select(
                        func.coalesce(func.sum(charged_tokens), 0) if token_window else func.count()
                    ).select_from(pending)
                )
                or 0
            )
            reserve = max(1, (data.limit or 0) // 10) if background else 0
            if remaining - spent - reserve < (tokens if token_window else 1):
                return False
    return True
