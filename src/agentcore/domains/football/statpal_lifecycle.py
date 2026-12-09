"""Host-local transfer progress and durable trial-expiry notices."""

import asyncio
from datetime import UTC, datetime, time, timedelta
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from pydantic import JsonValue
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from agentcore.contracts import AgentContext, Payload
from agentcore.domains.football.contracts import FootballInput, IngestionReport
from agentcore.domains.football.providers import ProviderFault
from agentcore.domains.football.repositories import UsageRow
from agentcore.domains.football.research.store import ResearchRow
from agentcore.domains.football.statpal_access import (
    HTTP_KIND,
    PROVIDER,
    STOP_BUFFER,
    Trial,
    client_for,
    local_cutoff,
)
from agentcore.domains.football.statpal_acquisition import REPORT, acquire
from agentcore.domains.football.statpal_catalog import latest_catalog
from agentcore.domains.football.statpal_progress import progress
from agentcore.domains.football.statpal_scope import SeasonScope
from agentcore.domains.football.statpal_temporal import ARCHIVE_REPORT, licensed_experiment
from agentcore.platform.events import EventKind, record
from agentcore.providers.efficiency import digest

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService


def status(
    db: Session,
    now: datetime,
    trial: Trial | None,
    seasons: SeasonScope,
    competitions: tuple[str, ...],
) -> Payload:
    state = trial.admission(now) if trial else "statpal_trial_unverified"
    cutoff = trial.local_until if trial else local_cutoff()
    close = trial.end_at() if trial else cutoff
    zone = ZoneInfo(trial.reset_timezone) if trial else UTC
    day = now.astimezone(zone).date()
    quota = db.get(UsageRow, (PROVIDER, day))
    report = db.scalar(
        select(ResearchRow)
        .where(ResearchRow.kind == REPORT)
        .order_by(ResearchRow.created_at.desc())
        .limit(1)
    )
    access = db.scalar(
        select(ResearchRow)
        .where(
            ResearchRow.kind.in_((HTTP_KIND, "statpal_probe_receipt")),
            or_(
                ResearchRow.data["outcome"].astext == "observed",
                ResearchRow.data["status"].astext == "http_ok",
            ),
        )
        .order_by(ResearchRow.created_at.desc())
        .limit(1)
    )
    catalog = latest_catalog(db)
    coverage = db.scalar(
        select(ResearchRow)
        .where(ResearchRow.kind == "statpal_live_coverage")
        .order_by(ResearchRow.created_at.desc())
        .limit(1)
    )
    coverage_rows = coverage.data.get("by_competition") if coverage else None
    matches_by_scope = coverage_rows if isinstance(coverage_rows, dict) else {}
    provider_usage = db.scalar(
        select(ResearchRow)
        .where(
            ResearchRow.kind == HTTP_KIND,
            ResearchRow.data["provider_day"].astext == day.isoformat(),
            ResearchRow.data["provider_requests"].astext.is_not(None),
        )
        .order_by(ResearchRow.created_at.desc())
        .limit(1)
    )
    inventory = progress(db, now, seasons, competitions, catalog)
    archive = db.scalar(
        select(ResearchRow)
        .where(ResearchRow.kind == ARCHIVE_REPORT)
        .order_by(ResearchRow.created_at.desc())
        .limit(1)
    )
    requested = quota.requests if quota else 0
    received, reserved = (quota.received_bytes, quota.held_bytes) if quota else (0, 0)
    return {
        "state": state,
        "authenticated_at": access.created_at.isoformat() if access else None,
        "expires_at": trial.expires_at.isoformat() if trial and trial.expires_at else None,
        "local_until": cutoff.isoformat() if cutoff else None,
        "stop_at": (close - STOP_BUFFER).isoformat() if close else None,
        "seconds_left": max(0, int((close - now).total_seconds())) if close else None,
        "renewal": trial.renewal if trial else "unknown",
        "no_request_charges_verified": bool(trial and trial.no_request_charges),
        "request_charges_authorized": bool(trial and trial.request_charges_authorized),
        "quota_day": day.isoformat(),
        "next_local_quota_reset": datetime.combine(
            day + timedelta(days=1), time.min, zone
        ).isoformat()
        if trial
        else None,
        "requests": requested,
        "provider_requests": provider_usage.data.get("provider_requests")
        if provider_usage
        else None,
        "provider_usage_at": provider_usage.created_at.isoformat() if provider_usage else None,
        "request_limit": trial.request_limit if trial else None,
        "remaining_requests": max(0, trial.request_limit - requested) if trial else None,
        "wire_bytes": received,
        "reserved_wire_bytes": reserved,
        "bandwidth_limit": trial.bandwidth_bytes if trial else None,
        "remaining_wire_bytes": max(0, trial.bandwidth_bytes - received - reserved)
        if trial
        else None,
        "stored_batches": inventory["batches"],
        "progress": inventory,
        "archive_experiment": {
            key: archive.data[key]
            for key in ("fixtures", "heldout_start", "metrics")
            if key in archive.data
        }
        if archive
        else None,
        "catalog_checked_at": catalog.checked_at.isoformat() if catalog else None,
        "competitions": [
            {
                "competition": row.competition,
                "active": row.active_season,
                "matches_seasons": len(row.matches),
                "standings_seasons": len(row.standings),
                "oldest_match_season": min(row.matches) if row.matches else None,
                "fixtures_sample": matches_by_scope.get(row.competition),
            }
            for row in catalog.leagues
        ]
        if catalog
        else list[JsonValue](),
        "last_acquisition": report.data if report else None,
    }


def notice(db: Session, trial: Trial, run: str, now: datetime) -> None:
    end = trial.end_at()
    remaining = end - now
    if remaining <= timedelta(0):
        return
    threshold = next((hours for hours in (24, 48, 72) if remaining <= timedelta(hours=hours)), None)
    if threshold is None:
        return
    key = digest([trial.key_binding, end.astimezone(UTC).isoformat(), threshold])
    record(
        db,
        f"statpal-expiry:{key}",
        EventKind.SOURCE_TRIAL_EXPIRING,
        PROVIDER,
        now,
        {
            "run": run,
            "expires_at": end.isoformat(),
            "deadline_kind": "provider" if trial.expires_at == end else "local",
            "threshold": threshold,
            "renewal": trial.renewal,
        },
        notify=True,
    )


async def scheduled(
    football: "FootballService", context: AgentContext, _request: FootballInput
) -> IngestionReport:
    context.require("football:statpal-acquire")
    sessions = football.repository.sessions
    try:
        trial = client_for(sessions).trial
    except ProviderFault:
        trial = None
    now = datetime.now(UTC)
    if trial:
        with sessions.begin() as db:
            notice(db, trial, str(context.run_id), now)
    result = (
        {"state": "morning_workflow_priority"}
        if now.astimezone(ZoneInfo("Europe/Istanbul")).hour in (7, 8)
        else await acquire(football)
    )
    if trial and result.get("state") == "processed":
        await asyncio.to_thread(licensed_experiment, football, trial, datetime.now(UTC))
    return IngestionReport(
        title="StatPal futbol veri alımı",
        source=PROVIDER,
        status=str(result["state"]),
        competition="all",
        season=football.current,
        coverage={"planned": int(str(result.get("planned", 0)))},
    )
