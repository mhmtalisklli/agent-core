import tomllib
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from croniter import croniter
from pydantic import AwareDatetime, Field, TypeAdapter, model_validator

from agentcore.contracts import Contract, Payload

CRITICAL_PRIORITY = 30
DEFAULT_QUEUE_SECONDS = 300
type RunLane = Literal["standard", "critical"]


class Schedule(Contract):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    workflow: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    input: Payload = Field(default_factory=dict)
    timezone: str = "Europe/Istanbul"
    interval_seconds: int | None = Field(default=None, ge=5, le=604800)
    cron: str | None = None
    once: AwareDatetime | None = None
    manual_only: bool = False
    enabled: bool = True
    notify_on_success: bool = False
    notify_on_change: bool = False
    missed: Literal["skip", "latest", "catch_up"] = "latest"
    catch_up_limit: int = Field(default=10, ge=1, le=30)
    grace_seconds: int = Field(default=60, ge=1, le=3600)
    max_queue_seconds: int = Field(default=DEFAULT_QUEUE_SECONDS, ge=5, le=86400)
    max_duration_seconds: int = Field(default=120, ge=5, le=3600)
    max_attempts: int = Field(default=1, ge=1, le=3)
    retry_seconds: int = Field(default=60, ge=5, le=3600)
    priority: int = Field(default=20, ge=10, le=40)
    resume_after_deadline: bool = False

    @model_validator(mode="after")
    def validate_schedule(self) -> "Schedule":
        ZoneInfo(self.timezone)
        if (
            sum(value is not None for value in (self.interval_seconds, self.cron, self.once))
            + self.manual_only
            != 1
        ):
            raise ValueError("Configure one schedule trigger")
        if self.cron and (len(self.cron.split()) != 5 or not croniter.is_valid(self.cron)):
            raise ValueError("Expected valid five-field cron")
        return self

    def following(self, after: datetime) -> datetime | None:
        if self.once is not None or self.manual_only:
            return None
        if self.interval_seconds is not None:
            return after + timedelta(seconds=self.interval_seconds)
        assert self.cron is not None
        return (
            croniter(self.cron, after.astimezone(ZoneInfo(self.timezone)))
            .get_next(datetime)
            .astimezone(UTC)
        )

    def first(self, now: datetime) -> datetime | None:
        return self.once.astimezone(UTC) if self.once else self.following(now)

    def catch_up_floor(self, now: datetime) -> datetime:
        if self.cron:
            cursor = croniter(
                self.cron, (now + timedelta(microseconds=1)).astimezone(ZoneInfo(self.timezone))
            )
            latest = now
            for _ in range(self.catch_up_limit):
                latest = cursor.get_prev(datetime).astimezone(UTC)
            return latest
        return self.once or now

    def fingerprint(self) -> str:
        omit = {"catch_up_limit"} if self.missed != "catch_up" else set()
        if self.max_queue_seconds == DEFAULT_QUEUE_SECONDS:
            omit.add("max_queue_seconds")
        if not self.resume_after_deadline:
            omit.add("resume_after_deadline")
        if not self.notify_on_success:
            omit.add("notify_on_success")
        if not self.notify_on_change:
            omit.add("notify_on_change")
        if not self.manual_only:
            omit.add("manual_only")
        return sha256(self.model_dump_json(exclude=omit).encode()).hexdigest()


def load(path: Path) -> dict[str, Schedule]:
    with path.open("rb") as stream:
        rows = TypeAdapter(list[Schedule]).validate_python(tomllib.load(stream)["schedules"])
    result = {row.id: row for row in rows}
    if len(rows) > 32:
        raise ValueError("At most 32 provisioned schedules are supported")
    if len(rows) != len(result):
        raise ValueError("Duplicate schedule ID")
    return result
