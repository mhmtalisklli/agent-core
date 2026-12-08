from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, time, timedelta
from threading import Lock
from time import monotonic
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import Engine, Select, create_engine, func, select, text
from sqlalchemy.orm import Session, sessionmaker

from agentcore.dashboard.contracts import ZONE, Page, PageQuery, Period
from agentcore.settings import Settings


def reader(settings: Settings) -> Engine:
    return create_engine(
        settings.sqlalchemy_url,
        hide_parameters=True,
        pool_pre_ping=True,
        pool_size=2,
        max_overflow=0,
        pool_timeout=2,
        connect_args={
            "connect_timeout": 3,
            "options": (
                "-c timezone=UTC -c default_transaction_read_only=on "
                "-c statement_timeout=5000 -c lock_timeout=400"
            ),
        },
    )


class ReadStore:
    def __init__(self, engine: Engine) -> None:
        self.sessions = sessionmaker(engine, expire_on_commit=False)

    @contextmanager
    def snapshot(self) -> Iterator[Session]:
        with self.sessions.begin() as db:
            db.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
            yield db


class Sample[T]:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.lock = Lock()
        self.value: T | None = None
        self.expires_at = 0.0

    def get(self, fetch: Callable[[], T]) -> T:
        with self.lock:
            if self.value is None or self.expires_at <= monotonic():
                self.value = fetch()
                self.expires_at = monotonic() + self.seconds
            return self.value


def utc_range(period: Period) -> tuple[datetime | None, datetime | None]:
    zone = ZoneInfo(ZONE)
    return (
        datetime.combine(period.start, time.min, zone).astimezone(UTC) if period.start else None,
        datetime.combine(period.end, time.max, zone).astimezone(UTC) + timedelta(microseconds=1)
        if period.end and period.end < date.max
        else None,
    )


def today() -> date:
    return datetime.now(ZoneInfo(ZONE)).date()


def like(search: str) -> str:
    return "%" + search.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def page_of[T, R](
    db: Session, query: Select[T], opts: PageQuery, map_item: Callable[[T], R]
) -> Page[R]:
    total = db.scalar(select(func.count()).select_from(query.order_by(None).subquery())) or 0
    batch = db.scalars(query.offset(opts.offset).limit(opts.size))
    return Page(
        items=[map_item(item) for item in batch], total=total, page=opts.page, size=opts.size
    )


def slice_of[T](rows: list[T], opts: PageQuery) -> Page[T]:
    return Page(
        items=rows[opts.offset : opts.offset + opts.size],
        total=len(rows),
        page=opts.page,
        size=opts.size,
    )


def object_of(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}
