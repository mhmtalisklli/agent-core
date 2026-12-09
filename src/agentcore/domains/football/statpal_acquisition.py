"""Resumable StatPal acquisition for the configured football competitions."""

import asyncio
import shutil
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from pydantic import JsonValue
from sqlalchemy import func, or_, select
from sqlalchemy.dialects.postgresql import distinct_on, insert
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
    Trial,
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
    NOT_STARTED,
    POST_MATCH,
    MatchEvidence,
    match_rows,
    normalize_match,
    scoped_content,
    source_day,
    source_timestamp,
)
from agentcore.domains.football.statpal_index import index_observation
from agentcore.domains.football.statpal_scope import SeasonScope, canonical_season, season_year
from agentcore.domains.football.statpal_store import StatPalObservationRow, expire, preserve_many
from agentcore.providers.efficiency import digest, single_flight

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

CHECKPOINT = "statpal_checkpoint"
REPORT = "statpal_acquisition"
INITIAL_CONCURRENCY = 4
MAX_CONCURRENCY = 8
MIN_DISK_RESERVE_BYTES = 1 << 30
CATALOG_AGE = timedelta(hours=12)
FACT_KINDS: dict[str, FactKind] = {
    "weather": "estimate",
    "storylines": "interpretation",
    "lineups": "estimate",
}
SEASON_SOURCES = ("fixtures", "standings")
PROFILE_SCOPES = frozenset({"team", "player", "coach"})
STOP_REASONS = frozenset(
    {
        "statpal_request_limit",
        "statpal_transfer_limit",
        "statpal_rate_limited",
        "trial_window_closed",
        "statpal_trial_or_cost_limit",
        "statpal_http_401",
        "statpal_http_403",
    }
)
TRANSIENT = frozenset(
    {
        "statpal_http_500",
        "statpal_http_502",
        "statpal_http_503",
        "statpal_http_504",
        "statpal_transport_error",
    }
)
TIMESTAMPS = (
    "retrieved_at",
    "available_at",
    "source_updated_at",
    "published_at",
    "updated",
    "updated_ts",
)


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
        return digest(
            [
                self.scope,
                self.competition,
                self.values,
                self.refresh,
                self.canonical_season,
                self.related,
                self.kickoff.isoformat() if self.kickoff else None,
            ]
        )


@dataclass(frozen=True)
class CompletedWork:
    work: Work
    state: str
    result: Payload
    started: datetime
    tries: int


def acquisition_plan(
    catalog: Catalog,
    evidence: list[MatchEvidence],
    entities: list[tuple[str, str]],
    now: datetime,
    seasons: SeasonScope,
) -> list[Work]:
    hourly = now.strftime("%Y%m%dT%H")
    daily, weekly = now.date().isoformat(), now.strftime("%G-W%V")
    remaining: dict[str, Work] = {}
    for league in catalog.leagues:
        scope = league.competition
        active = league.active_season
        for endpoint in SEASON_SOURCES:
            supported = league.matches if endpoint == "fixtures" else league.standings
            available = set(supported) | ({active} if active else set())
            for season in reversed(seasons.seasons):
                if season not in available:
                    continue
                current = season == active
                values = {"league": league.statpal_id}
                if not current:
                    values["season"] = season
                year = int(season[:4])
                priority = (
                    0
                    if current and endpoint == "fixtures"
                    else 4
                    if current
                    else 5
                    if year == seasons.current - 1
                    else 7
                )
                work = Work(
                    endpoint,
                    scope,
                    values,
                    priority,
                    f"{season}:{hourly}" if current else season,
                    canonical_season(season),
                )
                remaining.setdefault(work.key, work)
        work = Work(
            "league_stats", scope, {"league": league.statpal_id}, 4, daily, canonical_season(active)
        )
        remaining.setdefault(work.key, work)
    plan = Work("availability", None, {}, 2, hourly)
    remaining[plan.key] = plan
    supported_leagues = {league.competition: league.statpal_id for league in catalog.leagues}
    for match in evidence:
        if match.competition not in supported_leagues or not seasons.contains(match.season):
            continue
        if match.provider_status.casefold() in POST_MATCH and match.day <= now.date():
            fresh = now.date() - match.day <= timedelta(days=2)
            match_year = season_year(match.season)
            values = {
                "league": supported_leagues[match.competition],
                "date": match.day.strftime("%d.%m.%Y"),
            }
            work = Work(
                "stats",
                match.competition,
                values,
                3
                if match_year == seasons.current
                else 6
                if match_year == seasons.current - 1
                else 7,
                daily if fresh else match.day.isoformat(),
                canonical_season(match.season),
            )
            remaining.setdefault(work.key, work)
        kickoff = match.mapping.kickoff
        native_upcoming = (
            kickoff is None
            and match.provider_status.casefold() in NOT_STARTED
            and now.date() <= match.day <= now.date() + timedelta(days=2)
        )
        if (kickoff and now < kickoff <= now + timedelta(days=2)) or native_upcoming:
            for endpoint in ("lineups", "weather", "storylines"):
                work = Work(
                    endpoint,
                    match.competition,
                    {"match_id": match.provider_match},
                    1,
                    hourly,
                    canonical_season(match.season),
                    match.mapping.canonical if match.mapping.state == "matched" else None,
                    kickoff,
                )
                remaining.setdefault(work.key, work)
        for identifier in match.team_ids:
            if identifier:
                work = Work("team", None, {"entity": identifier}, 8, weekly)
                remaining.setdefault(work.key, work)
    for endpoint, identifier in entities:
        work = Work(endpoint, None, {"entity": identifier}, 9, weekly)
        remaining.setdefault(work.key, work)
    recent_first = sorted(
        remaining.values(),
        key=lambda item: (
            season_year(item.canonical_season) or 0,
            item.refresh,
            item.scope,
            item.key,
        ),
        reverse=True,
    )
    return sorted(recent_first, key=lambda item: item.priority)


def previous_matches(
    db: Session, now: datetime, seasons: SeasonScope
) -> tuple[list[MatchEvidence], list[tuple[str, str]]]:
    season = StatPalObservationRow.payload["season"].astext
    entity = StatPalObservationRow.payload["entity"].astext
    partition = (StatPalObservationRow.scope, StatPalObservationRow.competition, season, entity)
    rows = db.scalars(
        select(StatPalObservationRow)
        .ext(distinct_on(*partition))
        .outerjoin(
            ResearchRow,
            (ResearchRow.kind == CHECKPOINT)
            & (ResearchRow.data["observation"].astext == StatPalObservationRow.key),
        )
        .where(
            StatPalObservationRow.scope.in_(("fixtures", "team")),
            or_(
                StatPalObservationRow.retain_until.is_(None),
                StatPalObservationRow.retain_until > now,
            ),
        )
        .order_by(
            *partition,
            func.coalesce(ResearchRow.created_at, StatPalObservationRow.retrieved_at).desc(),
            StatPalObservationRow.key,
        )
        .execution_options(yield_per=100)
    )
    matched: dict[tuple[str, str], MatchEvidence] = {}
    teams: set[str] = set()
    entities: set[tuple[str, str]] = set()
    for row in rows:
        if row.scope == "fixtures":
            for item in items(row.payload.get("matches")):
                evidence = MatchEvidence.model_validate(item)
                if seasons.contains(evidence.season):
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
    work_key = ResearchRow.data["work"].astext
    rows = db.scalars(
        select(ResearchRow)
        .ext(distinct_on(work_key))
        .where(ResearchRow.kind == CHECKPOINT)
        .order_by(work_key, ResearchRow.created_at.desc(), ResearchRow.key.desc())
        .execution_options(yield_per=200)
    )
    states: dict[str, Payload] = {}
    for row in rows:
        if isinstance(work := row.data.get("work"), str):
            states[work] = row.data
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
    seasons: SeasonScope,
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
        "season": work.canonical_season,
        "entity": work.values.get("entity"),
        "match_id": work.values.get("match_id"),
    }
    if work.scope in {"fixtures", "stats"} and work.competition:
        requested = work.values.get("date")
        normalized: list[JsonValue] = [
            evidence.model_dump(mode="json")
            | {"details": scoped_content(evidence.details, seasons)}
            for row in match_rows(body, work.scope)
            if (
                evidence := normalize_match(
                    row,
                    work.competition,
                    work.canonical_season,
                    canonical,
                    now,
                )
            )
            and seasons.contains(evidence.season)
            and season_year(evidence.season) == season_year(work.canonical_season)
            and evidence.day >= seasons.first_day
            and (not requested or evidence.day.strftime("%d.%m.%Y") == requested)
        ]
        return base | {"matches": normalized}
    content: JsonValue
    if work.scope == "availability":
        root = dictionary(body.get("injuries_suspensions"))
        content = [
            row for row in items(root.get("league")) if native_id(row.get("id")) in league_ids
        ]
    elif work.scope in PROFILE_SCOPES:
        root = body
        item = dictionary(body.get(work.scope))
        content = item if native_id(item.get("id")) == work.values.get("entity") else {}
    elif work.scope in FACT_KINDS:
        root = dictionary(body.get("meta")) if work.scope == "storylines" else body
        content = {key: value for key, value in body.items() if key not in {"meta", "error"}}
        if work.scope != "weather" and native_id(root.get("main_id")) != work.values.get(
            "match_id"
        ):
            content = {}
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
    return base | {"content": scoped_content(content, seasons)}


def fetch_work(
    football: "FootballService",
    client: StatPalClient,
    work: Work,
    checkpoint: Payload,
    league_ids: set[str],
    canonical: list[Fixture] | None = None,
) -> CompletedWork:
    trial = client.trial
    assert trial is not None
    seasons = football.statpal_seasons
    started = datetime.now(UTC)
    tries = int(str(checkpoint.get("tries", "0"))) + 1
    if work.scope in {"fixtures", "standings", "stats"} and not seasons.contains(
        work.values.get("season", work.canonical_season)
    ):
        return CompletedWork(work, "statpal_season_excluded", {}, started, tries)
    day = source_day(work.values.get("date"))
    if day and day < seasons.first_day:
        return CompletedWork(work, "statpal_season_excluded", {}, started, tries)
    result: Payload = {}
    try:
        body = client.fetch(work.scope, work.values)
        if canonical is None:
            canonical = (
                football.repository.fixtures(work.competition, work.canonical_season)
                if work.competition and work.canonical_season
                else []
            )
        result = normalize(work, body, canonical, league_ids, datetime.now(UTC), seasons)
        result["derived_context_allowed"] = trial.retain_derived_features
        result["training_allowed"] = trial.training
        state = "observed" if result.get("matches") or result.get("content") else "empty_response"
    except ProviderFault as error:
        state = str(error)
    return CompletedWork(work, state, result, started, tries)


def snapshot_key(work: Work, payload: Payload, until: datetime | None) -> str:
    stable = {key: value for key, value in payload.items() if key not in TIMESTAMPS}
    if isinstance(matches := stable.get("matches"), list):
        stable["matches"] = [
            {key: value for key, value in match.items() if key not in TIMESTAMPS}
            for match in items(matches)
        ]
    return digest(
        [
            work.scope,
            work.competition,
            work.values,
            work.related,
            stable,
            until.isoformat() if until else None,
        ]
    )


def save_batch(db: Session, trial: Trial, completed: list[CompletedWork]) -> None:
    done = datetime.now(UTC)
    observations, checkpoints = [], []
    until = trial.end_at() if trial.raw_retention == "during_trial" else None
    for item in completed:
        work, state, tries = item.work, item.state, item.tries
        if state in STOP_REASONS:
            continue
        retry = state in TRANSIENT and tries < 3
        snapshot = None
        if item.result and state == "observed":
            snapshot = snapshot_key(work, item.result, until)
            observations.append(
                {
                    "key": snapshot,
                    "work": work.key,
                    "scope": work.scope,
                    "competition": work.competition,
                    "retrieved_at": done,
                    "retain_until": until,
                    "payload": item.result,
                    "summary": index_observation(work.scope, item.result),
                }
            )
        checkpoints.append(
            {
                "key": f"statpal-checkpoint:{work.key}:{tries}",
                "kind": CHECKPOINT,
                "created_at": done,
                "data": {
                    "work": work.key,
                    "scope": work.scope,
                    "competition": work.competition,
                    "season": work.canonical_season,
                    "observation": snapshot,
                    "state": "retry" if retry else state,
                    "outcome": state,
                    "tries": tries,
                    "retry_at": (done + timedelta(minutes=15 * tries)).isoformat()
                    if retry
                    else None,
                    "started_at": item.started.isoformat(),
                },
            }
        )
    preserve_many(db, observations)
    if checkpoints:
        db.execute(
            insert(ResearchRow)
            .values(checkpoints)
            .on_conflict_do_nothing(index_elements=[ResearchRow.key])
        )


def run_work(
    football: "FootballService",
    client: StatPalClient,
    work: Work,
    checkpoint: Payload,
    league_ids: set[str],
) -> str:
    item = fetch_work(football, client, work, checkpoint, league_ids)
    assert client.trial is not None
    with client.sessions.begin() as db:
        save_batch(db, client.trial, [item])
    return item.state


async def acquire(football: "FootballService", maximum: int | None = None) -> Payload:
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
    if shutil.disk_usage(Path.cwd()).free < MIN_DISK_RESERVE_BYTES:
        return {"state": "statpal_disk_reserve", "expired": expired}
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
        remaining = (maximum if maximum is not None else trial.request_limit) - 1
        # The usage endpoint does not specify whether its own request is included.
        account_remaining = trial.request_limit - account_used - 1
        if account_remaining <= 0:
            return {"state": "statpal_request_limit"}
        with sessions() as db:
            catalog = latest_catalog(db)
        if not catalog or now - catalog.checked_at >= CATALOG_AGE:
            if min(remaining, account_remaining) < 2:
                return {"state": "catalog_request_budget"}
            try:
                catalog = await asyncio.to_thread(discover, client, football.enabled, probe=False)
            except ProviderFault as error:
                return {"state": str(error)}
            remaining -= 2
            account_remaining -= 2
        league_ids = {league.statpal_id for league in catalog.leagues}
        with sessions() as db:
            checkpoints = latest_checkpoints(db)
            quota = db.get(UsageRow, (PROVIDER, day))
            requests_left = min(
                account_remaining, trial.request_limit - (quota.requests if quota else 0)
            )
        remaining = min(remaining, requests_left)
        attempted: set[str] = set()
        canonical_sets: dict[tuple[str | None, str | None], list[Fixture]] = {}

        def plan_at_cutoff() -> list[Work]:
            with sessions() as db:
                fixtures, entities = previous_matches(db, now, football.statpal_seasons)
            return [
                work
                for work in acquisition_plan(
                    catalog, fixtures, entities, now, football.statpal_seasons
                )
                if work.key not in attempted and ready(checkpoints.get(work.key, {}), now)
            ]

        def canonical_for(work: Work) -> list[Fixture]:
            key = (work.competition, work.canonical_season)
            if key not in canonical_sets:
                canonical_sets[key] = (
                    football.repository.fixtures(work.competition, work.canonical_season)
                    if work.competition and work.canonical_season
                    else []
                )
            return canonical_sets[key]

        plan = plan_at_cutoff()
        initially_ready = len(plan)
        concurrency = INITIAL_CONCURRENCY
        peak_concurrency = 0
        inputs_changed = False
        estimate = 0
        outcomes: Counter[str] = Counter()
        stop = "ready_backlog_finished"
        while plan and remaining > 0 and monotonic() < deadline:
            size = min(remaining, concurrency)
            priority = plan[0].priority
            size = min(
                size,
                next((i for i, item in enumerate(plan[:size]) if item.priority != priority), size),
            )
            batch, plan = plan[:size], plan[size:]
            started = monotonic()
            estimate = max(estimate, sum(ENDPOINTS[item.scope].max_bytes + 1 for item in batch))
            peak_concurrency = max(peak_concurrency, len(batch))
            results = await asyncio.gather(
                *(
                    asyncio.to_thread(
                        fetch_work,
                        football,
                        client,
                        work,
                        checkpoints.get(work.key, {}),
                        league_ids,
                        canonical_for(work),
                    )
                    for work in batch
                )
            )
            with sessions.begin() as db:
                save_batch(db, trial, list(results))
            states = [item.state for item in results]
            outcomes.update(states)
            attempted.update(work.key for work in batch)
            remaining -= len(batch)
            if STOP_REASONS.intersection(states):
                stop = next(state for state in states if state in STOP_REASONS)
                break
            if TRANSIENT.intersection(states) or monotonic() - started > 4:
                concurrency = max(1, concurrency // 2)
            elif len(batch) == concurrency:
                concurrency = min(MAX_CONCURRENCY, concurrency + 1)
            inputs_changed |= any(
                item.work.scope in {"fixtures", "team"} and item.state == "observed"
                for item in results
            )
            if inputs_changed and (not plan or plan[0].priority != priority):
                # Newly seen fixtures and squads can expose higher-priority work.
                plan = plan_at_cutoff()
                inputs_changed = False
        else:
            if plan:
                stop = "request_budget" if not remaining else "scheduled_slice_complete"
        report: Payload = {
            "state": "processed",
            "ready": initially_ready,
            "planned": len(attempted),
            "pending_ready": len(plan)
            + sum(count for state, count in outcomes.items() if state in STOP_REASONS),
            "provider_requests_at_start": account_used,
            "maximum_in_flight_wire_bytes": estimate,
            "peak_concurrency": peak_concurrency,
            "stop_reason": stop,
            "outcomes": dict(outcomes),
            "expired": expired,
        }
        with sessions.begin() as db:
            ResearchStore.put(db, f"statpal-acquisition:{uuid4().hex}", REPORT, report, now)
        return report
