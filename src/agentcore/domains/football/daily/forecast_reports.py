"""Bind delivered owner reports to immutable forecast snapshots."""

from collections import Counter, defaultdict
from datetime import datetime
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from sqlalchemy import DateTime, cast, func, select
from sqlalchemy.orm import Session

from agentcore.communication.models import AccountRow, ConversationRow, DeliveryRow, MessageRow
from agentcore.contracts import Contract
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.persistence.models import RunRow
from agentcore.platform.models import OccurrenceRow

if TYPE_CHECKING:
    from agentcore.domains.football.daily.service import DailyMatch, DailyRun

KIND = "forecast_report"
WORKFLOWS = ("football_daily_research", "football_prospective_test")
ISTANBUL = ZoneInfo("Europe/Istanbul")


class ForecastReport(Contract):
    id: str | None = None
    forecast: str
    forecast_at: datetime
    kickoff_day: str
    fixtures: list[str]
    delivered_at: datetime
    provider: str = "telegram"


def link_reports(
    db: Session, audited: list[tuple["DailyRun", "DailyMatch"]], now: datetime
) -> None:
    by_record: dict[str, list[tuple[DailyRun, DailyMatch]]] = defaultdict(list)
    for run, match in audited:
        if run.record_key:
            by_record[run.record_key].append((run, match))
    if not by_record:
        return
    bound = set(db.scalars(select(ResearchRow.key).where(ResearchRow.kind == KIND)))
    receipt = (
        select(func.max(DeliveryRow.finished_at))
        .where(DeliveryRow.message_id == MessageRow.id, DeliveryRow.outcome == "accepted")
        .correlate(MessageRow)
        .scalar_subquery()
    )
    delivered = db.execute(
        select(
            MessageRow.id,
            func.coalesce(receipt, MessageRow.created_at),
            MessageRow.content["text"].astext,
            RunRow,
            OccurrenceRow.scheduled_at,
        )
        .join(RunRow, RunRow.id == MessageRow.run_id)
        .join(ConversationRow, ConversationRow.id == MessageRow.conversation_id)
        .join(AccountRow, AccountRow.id == MessageRow.account_id)
        .outerjoin(OccurrenceRow, OccurrenceRow.run_id == RunRow.id)
        .where(
            MessageRow.direction == "outbound",
            MessageRow.status == "sent",
            MessageRow.external_delivery_id.is_not(None),
            AccountRow.provider == "telegram",
            ConversationRow.account_id == MessageRow.account_id,
            ConversationRow.operator_id == RunRow.owner_id,
            func.coalesce(receipt, MessageRow.created_at) <= now,
            RunRow.workflow_id.in_(WORKFLOWS),
            RunRow.status == "succeeded",
        )
    )
    for message, stamp, body, execution, scheduled_at in delivered:
        key = f"forecast-report:{message}"
        if key in bound or not body:
            continue
        saved = (execution.output or {}).get("forecast_record")
        if isinstance(saved, str):
            record = saved
        elif execution.workflow_id == "football_prospective_test":
            record = f"daily-preview:{execution.id}"
        else:
            anchor = (scheduled_at or execution.created_at).astimezone(ISTANBUL).date()
            record = f"daily-v2:{execution.input.get('day') or anchor.isoformat()}"
        candidates = by_record.get(record, [])
        team_pairs = Counter(match.opposition for _, match in candidates)
        report_lines = body.splitlines()
        team_headers = {line.split(" · ", 1)[0].strip() for line in report_lines}
        matches = []
        for run, match in candidates:
            if run.created_at > stamp:
                continue
            teams = " – ".join(match.opposition)
            kickoff = match.kickoff.astimezone(ISTANBUL) if match.kickoff else None
            dated_header = f"{kickoff:%d.%m.%Y} | {kickoff:%H:%M} | {teams} | " if kickoff else ""
            if (dated_header and any(line.startswith(dated_header) for line in report_lines)) or (
                team_pairs[match.opposition] == 1 and teams in team_headers
            ):
                matches.append((run, match))
        if not matches:
            continue
        run = matches[0][0]
        report = ForecastReport(
            id=key,
            forecast=record,
            forecast_at=run.created_at,
            kickoff_day=run.day.isoformat(),
            fixtures=sorted({match.fixture for _, match in matches}),
            delivered_at=stamp,
        )
        ResearchStore.put(db, key, KIND, report.model_dump(mode="json"), now)


def available_reports(db: Session, fixture: str | None = None) -> list[ForecastReport]:
    reports = select(ResearchRow).where(ResearchRow.kind == KIND)
    if fixture is not None:
        reports = reports.where(ResearchRow.data["fixtures"].contains([fixture]))
    return [
        ForecastReport.model_validate(row.data).model_copy(update={"id": row.key})
        for row in db.scalars(
            reports.order_by(
                cast(ResearchRow.data["delivered_at"].astext, DateTime(timezone=True)).desc(),
                ResearchRow.key.desc(),
            ).limit(250)
        )
    ]
