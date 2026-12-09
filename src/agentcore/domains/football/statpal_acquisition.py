"""Resumable StatPal acquisition for the configured football competitions."""

import asyncio
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from pydantic import JsonValue
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from agentcore.contracts import Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.providers import ProviderFault
from agentcore.domains.football.repositories import UsageRow
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.domains.football.statpal_access import (
    ENDPOINTS,
    PROVIDER,
    FactKind,
    StatPalClient,
    client_for,
)
from agentcore.domains.football.statpal_catalog import (
    Catalog,
    dictionary,
    discover,
    items,
    latest_catalog,
    native_id,
)
from agentcore.domains.football.statpal_evidence import (
    FINISHED,
    MatchEvidence,
    match_rows,
    normalize_match,
    safe_value,
    source_timestamp,
)
from agentcore.domains.football.statpal_store import StatPalObservationRow, expire, preserve
from agentcore.providers.efficiency import digest, single_flight

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

CHECKPOINT = "statpal_checkpoint"
REPORT = "statpal_acquisition"
CONCURRENCY = 4
SCHEDULED_REQUESTS = 160
CATALOG_AGE = timedelta(hours=12)
FACT_KINDS: dict[str, FactKind] = {
    "weather": "estimate",
    "storylines": "interpretation",
    "lineups": "estimate",
}
SEASON_SOURCES = ("fixtures", "standings")
PROFILE_FIELDS = {
    "team": (
        "id",
        "name",
        "league_stats",
        "coach",
        "squad",
        "transfers",
        "venue_name",
        "venue_surface",
    ),
    "player": (
        "id",
        "name",
        "team_id",
        "position",
        "club_league_statistics",
        "club_domestic_cup_statistics",
        "club_intl_cup_statistics",
        "transfers",
        "sidelined_history",
    ),
    "coach": ("id", "name", "team_id", "career_stats"),
}


@dataclass(frozen=True)
class Work:
    scope: str
    competition: str | None
    values: dict[str, str]
    priority: int
    refresh: str
    canonical_season: str | None = None
    related: str | None = None
    kickoff: datetime | None = None

    @property
    def key(self) -> str:
        return digest([self.scope, self.competition, self.values, self.refresh, self.related])


def canonical_season(value: str | None) -> str | None:
    if not value:
        return None
    if len(value) == 9 and value[:2] == "20" and int(value[5:]) == int(value[:4]) + 1:
        return f"{value[:4]}-{value[-2:]}"
    # A one-year provider season is not interpreted as a two-year canonical season.
    return None


def acquisition_plan(
    catalog: Catalog,
    evidence: list[MatchEvidence],
    entities: list[tuple[str, str]],
    now: datetime,
) -> list[Work]:
    hourly = now.strftime("%Y%m%dT%H")
    daily = now.date().isoformat()
    remaining: dict[str, Work] = {}
    for league in catalog.leagues:
        scope = league.competition
        active = league.active_season
        for endpoint in SEASON_SOURCES:
            supported = league.matches if endpoint == "fixtures" else league.standings
            for season in sorted(set(supported) | ({active} if active else set()), reverse=True):
                current = season == active
                values = {"league": league.statpal_id}
                if not current:
                    values["season"] = season
                work = Work(
                    endpoint,
                    scope,
                    values,
                    2 if current else 6,
                    f"{season}:{hourly}" if current else season,
                    canonical_season(season),
                )
                remaining.setdefault(work.key, work)
        work = Work("league_stats", scope, {"league": league.statpal_id}, 5, daily)
        remaining.setdefault(work.key, work)
    plan = Work("availability", None, {}, 0, hourly)
    remaining[plan.key] = plan
    supported_leagues = {league.competition: league.statpal_id for league in catalog.leagues}
    for match in evidence:
        if match.competition not in supported_leagues:
            continue
        if match.provider_status.casefold() in FINISHED and match.day <= now.date():
            fresh = now.date() - match.day <= timedelta(days=2)
            values = {
                "league": supported_leagues[match.competition],
                "date": match.day.strftime("%d.%m.%Y"),
            }
            work = Work(
                "stats",
                match.competition,
                values,
                1 if fresh else 5,
                daily if fresh else match.day.isoformat(),
                canonical_season(match.season),
            )
            remaining.setdefault(work.key, work)
        if (
            match.mapping.kickoff
            and match.mapping.canonical
            and now < match.mapping.kickoff <= now + timedelta(days=2)
        ):
            for endpoint in ("lineups", "weather", "storylines"):
                work = Work(
                    endpoint,
                    match.competition,
                    {"match_id": match.provider_match},
                    3,
                    hourly,
                    canonical_season(match.season),
                    match.mapping.canonical,
                    match.mapping.kickoff,
                )
                remaining.setdefault(work.key, work)
        for identifier in match.team_ids:
            if identifier:
                work = Work("team", None, {"entity": identifier}, 7, daily)
                remaining.setdefault(work.key, work)
    for endpoint, identifier in entities:
        work = Work(endpoint, None, {"entity": identifier}, 8, daily)
        remaining.setdefault(work.key, work)
    recent_first = sorted(
        remaining.values(), key=lambda item: (item.refresh, item.scope, item.key), reverse=True
    )
    return sorted(recent_first, key=lambda item: item.priority)


def previous_matches(
    db: Session, now: datetime
) -> tuple[list[MatchEvidence], list[tuple[str, str]]]:
    rows = db.scalars(
        select(StatPalObservationRow)
        .where(
            StatPalObservationRow.scope.in_(("fixtures", "team")),
            or_(
                StatPalObservationRow.retain_until.is_(None),
                StatPalObservationRow.retain_until > now,
            ),
        )
        .order_by(StatPalObservationRow.retrieved_at.desc())
        .execution_options(yield_per=100)
    )
    matched: dict[tuple[str, str], MatchEvidence] = {}
    teams: set[str] = set()
    entities: set[tuple[str, str]] = set()
    for row in rows:
        if row.scope == "fixtures":
            for item in items(row.payload.get("matches")):
                evidence = MatchEvidence.model_validate(item)
                matched.setdefault((evidence.competition, evidence.provider_match), evidence)
        else:
            item = dictionary(row.payload.get("content"))
            identifier = native_id(item.get("id"))
            if not identifier or identifier in teams:
                continue
            teams.add(identifier)
            coach = native_id(dictionary(item.get("coach")).get("id"))
            if coach:
                entities.add(("coach", coach))
            for player in items(dictionary(item.get("squad")).get("player")):
                if player_id := native_id(player.get("id")):
                    entities.add(("player", player_id))
    return list(matched.values()), sorted(entities)


def latest_checkpoints(db: Session) -> dict[str, Payload]:
    rows = db.scalars(
        select(ResearchRow)
        .where(ResearchRow.kind == CHECKPOINT)
        .order_by(ResearchRow.created_at.desc(), ResearchRow.key.desc())
        .execution_options(yield_per=200)
    )
    states: dict[str, Payload] = {}
    for row in rows:
        if isinstance(work := row.data.get("work"), str):
            states.setdefault(work, row.data)
    return states


def ready(checkpoint: Payload, now: datetime) -> bool:
    if not checkpoint:
        return True
    outcome, retry_at = checkpoint.get("state"), checkpoint.get("retry_at")
    return (
        outcome == "retry" and isinstance(retry_at, str) and datetime.fromisoformat(retry_at) <= now
    )


def normalize(
    work: Work,
    body: dict[str, Any],
    canonical: list[Fixture],
    league_ids: set[str],
    now: datetime,
) -> Payload:
    base: Payload = {
        "provider": PROVIDER,
        "scope": work.scope,
        "retrieved_at": now.isoformat(),
        "available_at": now.isoformat(),
        "published_at": None,
        "source_updated_at": None,
        "kind": FACT_KINDS.get(work.scope, "observed"),
        "canonical": work.related,
    }
    if work.scope in {"fixtures", "stats"} and work.competition:
        requested = work.values.get("date")
        normalized: list[JsonValue] = [
            evidence.model_dump(mode="json")
            for row in match_rows(body, work.scope)
            if (
                evidence := normalize_match(
                    row,
                    work.competition,
                    work.refresh.split(":")[0] if work.scope == "fixtures" else None,
                    canonical,
                    now,
                )
            )
            and (not requested or evidence.day.strftime("%d.%m.%Y") == requested)
        ]
        return base | {"matches": normalized}
    content: JsonValue
    if work.scope == "availability":
        root = dictionary(body.get("injuries_suspensions"))
        content = [
            row for row in items(root.get("league")) if native_id(row.get("id")) in league_ids
        ]
    elif work.scope in PROFILE_FIELDS:
        root = body
        item = dictionary(body.get(work.scope))
        content = (
            {key: item[key] for key in PROFILE_FIELDS[work.scope] if key in item}
            if native_id(item.get("id")) == work.values.get("entity")
            else {}
        )
    elif work.scope in FACT_KINDS:
        root = body
        content = {key: value for key, value in body.items() if key not in {"meta", "error"}}
        if (
            work.scope == "lineups"
            and str(body.get("status", "")).strip().casefold() == "confirmed"
        ):
            base["kind"] = "observed"
    else:
        root = dictionary(body.get("standings", body.get("league-stats", body.get("league_stats"))))
        content = root
    updated = source_timestamp(root.get("updated_ts"))
    if updated:
        base.update(
            source_updated_at=updated.isoformat(), available_at=max(now, updated).isoformat()
        )
    if work.kickoff:
        base["phase"] = "pre_match" if max(now, updated or now) < work.kickoff else "post_match"
    return base | {"content": safe_value(content)}


def run_work(
    football: "FootballService",
    client: StatPalClient,
    work: Work,
    checkpoint: Payload,
    league_ids: set[str],
) -> str:
    trial = client.trial
    assert trial is not None
    result: Payload = {}
    started = datetime.now(UTC)
    try:
        body = client.fetch(work.scope, work.values)
        canonical = (
            football.repository.fixtures(work.competition, work.canonical_season)
            if work.competition and work.canonical_season
            else []
        )
        result = normalize(work, body, canonical, league_ids, datetime.now(UTC))
        result["derived_context_allowed"] = trial.retain_derived_features
        state = "observed" if result.get("matches") or result.get("content") else "empty_response"
    except ProviderFault as error:
        state = str(error)
    if state in {
        "statpal_request_limit",
        "statpal_transfer_limit",
        "statpal_rate_limited",
        "trial_window_closed",
        "statpal_trial_or_cost_limit",
    }:
        return state
    done = datetime.now(UTC)
    tries = int(str(checkpoint.get("tries", "0"))) + 1
    retry = (
        state in {"statpal_http_500", "statpal_http_503", "statpal_transport_error"} and tries < 3
    )
    with client.sessions.begin() as db:
        if result and state == "observed":
            preserve(
                db,
                work.key,
                work.key,
                work.scope,
                work.competition,
                done,
                trial.expires_at if trial.raw_retention == "during_trial" else None,
                result,
            )
        ResearchStore.put(
            db,
            f"statpal-checkpoint:{work.key}:{tries}",
            CHECKPOINT,
            {
                "work": work.key,
                "scope": work.scope,
                "competition": work.competition,
                "state": "retry" if retry else state,
                "outcome": state,
                "tries": tries,
                "retry_at": (done + timedelta(minutes=15 * tries)).isoformat() if retry else None,
                "started_at": started.isoformat(),
            },
            done,
        )
    return state


async def acquire(football: "FootballService", maximum: int = SCHEDULED_REQUESTS) -> Payload:
    now = datetime.now(UTC)
    deadline = monotonic() + 125
    sessions = football.repository.sessions
    with sessions.begin() as db:
        expired = expire(db)
    try:
        client = client_for(sessions)
    except ProviderFault as error:
        return {"state": str(error), "expired": expired}
    trial = client.trial
    state = trial.admission(now) if trial else "statpal_trial_unverified"
    if not trial or state != "ready":
        return {"state": state, "expired": expired}
    with single_flight(sessions, digest("statpal-acquisition")) as held:
        if not held:
            return {"state": "already_running"}
        day = now.astimezone(ZoneInfo(trial.reset_timezone)).date()
        try:
            provider_usage = await asyncio.to_thread(client.fetch, "usage", {})
        except ProviderFault as error:
            return {"state": str(error)}
        account_used = provider_usage.get("request_count")
        if (
            type(account_used) is not int
            or account_used < 0
            or provider_usage.get("current_date") != day.isoformat()
        ):
            return {"state": "statpal_quota_day_unverified"}
        maximum -= 1
        account_remaining = trial.request_limit - account_used
        if account_remaining <= 0:
            return {"state": "statpal_request_limit"}
        with sessions() as db:
            catalog = latest_catalog(db)
        if not catalog or now - catalog.checked_at >= CATALOG_AGE:
            if min(maximum, account_remaining) < 2:
                return {"state": "catalog_request_budget"}
            try:
                catalog = await asyncio.to_thread(discover, client, football.enabled, probe=False)
            except ProviderFault as error:
                return {"state": str(error)}
            maximum -= 2
            account_remaining -= 2
        league_ids = {league.statpal_id for league in catalog.leagues}
        with sessions() as db:
            fixtures, entities = previous_matches(db, now)
            checkpoints = latest_checkpoints(db)
            quota = db.get(UsageRow, (PROVIDER, day))
            requests_left = min(
                account_remaining, trial.request_limit - (quota.requests if quota else 0)
            )
            bytes_left = trial.bandwidth_bytes - (
                quota.received_bytes + quota.held_bytes if quota else 0
            )
        plan = [
            work
            for work in acquisition_plan(catalog, fixtures, entities, now)
            if ready(checkpoints.get(work.key, {}), now)
        ]
        selected, estimate = [], 0
        for work in plan[: max(0, min(maximum, requests_left))]:
            quote = ENDPOINTS[work.scope].max_bytes
            if estimate + quote <= bytes_left:
                selected.append(work)
                estimate += quote
        outcomes: Counter[str] = Counter()
        for index in range(0, len(selected), CONCURRENCY):
            if monotonic() >= deadline:
                break
            batch = selected[index : index + CONCURRENCY]
            results = await asyncio.gather(
                *(
                    asyncio.to_thread(
                        run_work, football, client, work, checkpoints.get(work.key, {}), league_ids
                    )
                    for work in batch
                )
            )
            outcomes.update(results)
            if any(
                result
                in {
                    "statpal_request_limit",
                    "statpal_transfer_limit",
                    "statpal_rate_limited",
                    "trial_window_closed",
                    "statpal_trial_or_cost_limit",
                }
                for result in results
            ):
                break
        report: Payload = {
            "state": "processed",
            "ready": len(plan),
            "planned": len(selected),
            "provider_requests_at_start": account_used,
            "worst_case_wire_bytes": estimate,
            "outcomes": dict(outcomes),
            "expired": expired,
        }
        with sessions.begin() as db:
            ResearchStore.put(db, f"statpal-acquisition:{uuid4().hex}", REPORT, report, now)
        return report
