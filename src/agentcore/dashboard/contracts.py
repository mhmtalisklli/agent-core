from datetime import date, datetime
from typing import Literal
from uuid import UUID

from pydantic import Field, model_validator

from agentcore.contracts import Contract

ZONE = "Europe/Istanbul"


class PageQuery(Contract):
    page: int = Field(default=1, ge=1, le=10_000)
    size: int = Field(default=25, ge=1, le=100)
    q: str = Field(default="", max_length=100)
    sort: str = Field(default="", max_length=40)
    direction: Literal["asc", "desc"] = "desc"

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.size


class Page[T](Contract):
    items: list[T]
    total: int
    page: int
    size: int


class Period(Contract):
    start: date | None = None
    end: date | None = None

    @model_validator(mode="after")
    def ordered(self) -> "Period":
        if self.start and self.end and self.start > self.end:
            raise ValueError("Start date must precede end date")
        return self


class Health(Contract):
    id: str
    state: Literal["healthy", "stale", "unavailable", "disabled", "unknown"]
    observed_at: datetime | None = None
    last_success: datetime | None = None
    duration_ms: float | None = None
    detail: str | None = None


class Resource(Contract):
    id: str
    percent: float | None
    used_bytes: int | None = None
    total_bytes: int | None = None


class SystemStatus(Contract):
    sampled_at: datetime
    started_at: datetime
    uptime_seconds: int
    host_uptime_seconds: int | None
    memory_bytes: int | None
    process_rss_bytes: int | None = None
    resources: list[Resource]
    services: list[Health]
    schema_revision: str | None = None
    scheduler_tick_ms: float | None = None


class ActionRequest(Contract):
    operation: Literal["pause", "resume", "cancel", "retry", "stop_premium"]
    target: str = Field(min_length=1, max_length=64)
    request_id: UUID
    confirm: Literal[True]


class ActionResult(Contract):
    operation: str
    target: str
    run_id: UUID | None = None
