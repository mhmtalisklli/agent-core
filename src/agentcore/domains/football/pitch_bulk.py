"""Resumable source-scoped PitchAPI research. Canonical predictions are read-only here."""

import asyncio
import json
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

import httpx
from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import distinct_on

from agentcore.contracts import AgentContext, Payload
from agentcore.domains.football.alternative_sources import (
    PITCH_DETAILS,
    PitchAPIProvider,
    pitch_season,
)
from agentcore.domains.football.contracts import Fixture, FootballInput, IngestionReport
from agentcore.domains.football.pitch_identity import normalized_club
from agentcore.domains.football.providers import MAX_BYTES, ProviderFault
from agentcore.domains.football.repositories import FootballRepository, ObservationRow, identity
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.security.secret_files import read_private_key

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

CORE = (*PITCH_DETAILS, "detail")
EXTRA = ("players/halves", "advanced", "advanced/network", "advanced/players", "momentum")
KNOWN_UNAVAILABLE = ["injuries", "suspensions", "player_availability", "team_news", "season_squads"]
MINIMUM_REMOTE_RESERVE = 100
ROUTINE_RESERVE = 100
CURRENT_LISTING_MAX_AGE = timedelta(hours=3)
OUTCOME_RETRY_AGE = timedelta(days=3)
OUTCOME_RETRY_DELAY = timedelta(hours=2)
OUTCOME_FIELDS = ("stats", "detail", "events")

type DetailWork = tuple[str, str, str, str, str]


class PitchBulkClient(PitchAPIProvider):
    """Share a paced HTTPS connection pool. Each actual attempt reserves a quota slot."""

    def __init__(self, repository: FootballRepository, client: httpx.AsyncClient) -> None:
        super().__init__("pitchapi", repository, approved=True)
        self.repository = repository
        self.client = client
        self.gate = asyncio.Lock()
        self.next_at = 0.0
        self.attempts = 0
        self.failures: Counter[str] = Counter()
        self.stop_reason: str | None = None

    async def read(self, path: str, params: dict[str, str]) -> Any:
        async with self.gate:
            if self.stop_reason:
                raise ProviderFault(self.stop_reason)
            loop = asyncio.get_running_loop()
            await asyncio.sleep(max(0, self.next_at - loop.time()))
            self.next_at = loop.time() + 0.12
            self.repository.reserve("pitchapi", routine_reserve=ROUTINE_RESERVE)
            self.attempts += 1
        try:
            async with self.client.stream("GET", path.lstrip("/"), params=params) as response:
                if response.status_code in {401, 403, 429}:
                    self.stop_reason = f"http_{response.status_code}"
                    raise ProviderFault(self.stop_reason)
                if response.status_code != 200:
                    raise ProviderFault(f"http_{response.status_code}")
                value = response.headers.get("x-quota-remaining", "")
                if response.headers.get("x-quota-limit") != "15000" or not value.isdecimal():
                    self.stop_reason = "free_quota_unverified"
                    raise ProviderFault(self.stop_reason)
                remaining = int(value)
                self.quota = {
                    "x-quota-limit": 15000,
                    "x-quota-remaining": min(
                        remaining, self.quota.get("x-quota-remaining", remaining)
                    ),
                }
                if remaining <= MINIMUM_REMOTE_RESERVE:
                    self.stop_reason = "remote_quota_reserve"
                raw = bytearray()
                async for chunk in response.aiter_bytes():
                    raw.extend(chunk)
                    if len(raw) > MAX_BYTES:
                        raise ProviderFault("response_limit")
                body = json.loads(raw)
                if not isinstance(body, dict) or "error" in body or "data" not in body:
                    raise ProviderFault("invalid_pitch_response")
                return body["data"]
        except httpx.TransportError:
            self.failures["transport_unavailable"] += 1
            raise ProviderFault("transport_unavailable") from None
        except json.JSONDecodeError:
            self.failures["invalid_pitch_response"] += 1
            raise ProviderFault("invalid_pitch_response") from None
        except ProviderFault as error:
            self.failures[str(error)] += 1
            raise


def source_id(value: Any, prefix: str) -> str | None:
    return (
        value
        if isinstance(value, str) and re.fullmatch(prefix + r"_[A-Za-z0-9]{6}", value)
        else None
    )


def kickoff(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        at = datetime.fromisoformat(value)
        return at.astimezone(UTC) if at.tzinfo else None
    except ValueError:
        return None


def finished_detail(state: Any, fetched_at: datetime) -> bool:
    """Recognize completed detail checkpoints written before an explicit phase was stored."""
    stamp = kickoff(state)
    return state == "finished" or (stamp is not None and stamp < fetched_at)


def detail_phase(data: Payload, retrieved: datetime) -> str:
    phase = data.get("phase")
    if phase == "pre_match":
        return phase
    return "post_match" if finished_detail(data.get("fixture_state"), retrieved) else "pre_match"


def record(db: Any, key: str, kind: str, payload: Payload, now: datetime) -> None:
    fingerprint = sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    ResearchStore.put(db, f"{key}:{fingerprint}", kind, payload, now)


def read_rows(football: "FootballService", kind: str) -> list[ResearchRow]:
    with football.repository.sessions() as db:
        return list(
            db.scalars(
                select(ResearchRow)
                .where(ResearchRow.kind == kind)
                .order_by(ResearchRow.created_at, ResearchRow.key)
            )
        )


def reconcile_listing(rows: list[Any], canonical: list[Any]) -> dict[str, Any]:
    """Require unambiguous teams, stage by unique pair, and compatible score/date evidence."""
    pairs = defaultdict(list)
    for fixture in canonical:
        pairs[normalized_club(fixture.home.name), normalized_club(fixture.away.name)].append(
            fixture
        )
    by_id = defaultdict(list)
    for row in rows:
        if mid := source_id(row.get("id"), "m"):
            by_id[mid].append(row)
    result: dict[str, Any] = {}
    for mid, group in by_id.items():
        row = group[0]
        if any(other != row for other in group[1:]):
            result[mid] = {"status": "conflicting_source_duplicate"}
            continue
        pair = tuple(normalized_club(row[side]["name"]) for side in ("home_team", "away_team"))
        possible = pairs.get((pair[0], pair[1]), [])
        at = kickoff(row.get("time_utc"))
        if len(possible) != 1 or not at:
            result[mid] = {"status": "ambiguous_pair" if possible else "team_or_fixture_unmapped"}
            continue
        target = possible[0]
        expected = target.kickoff.date() if target.kickoff else target.source_date
        if abs((at.date() - expected).days) > 1:
            result[mid] = {"status": "date_disagreement", "candidate": identity(target)}
            continue
        score = (row.get("score_home"), row.get("score_away"))
        if (
            target.result
            and row.get("status") == "finished"
            and score != (target.result.home, target.result.away)
        ):
            result[mid] = {"status": "score_disagreement", "candidate": identity(target)}
            continue
        result[mid] = {
            "status": "matched",
            "canonical": identity(target),
            "teams": {
                row["home_team"]["id"]: target.home.id,
                row["away_team"]["id"]: target.away.id,
            },
        }
    reverse: dict[str, set[str]] = defaultdict(set)
    for provider_id, decision in result.items():
        if "canonical" in decision:
            reverse[decision["canonical"]].add(provider_id)
    canonicals = {identity(fixture): fixture for fixture in canonical}
    pair_dates = Counter(
        (group[0]["home_team"]["id"], group[0]["away_team"]["id"], group[0].get("date"))
        for group in by_id.values()
        if group[0].get("status") == "not_started"
    )
    for mid, item in result.items():
        if "canonical" in item and len(reverse[item["canonical"]]) > 1:
            row = by_id[mid][0]
            at = kickoff(row.get("time_utc"))
            canonical_row = canonicals[item["canonical"]]
            exact = {
                other
                for other in reverse[item["canonical"]]
                if canonical_row.kickoff == kickoff(by_id[other][0].get("time_utc"))
            }
            independent = canonical_row.source.provider != "pitchapi" and (
                canonical_row.corroboration is None
                or canonical_row.corroboration.provider != "pitchapi"
            )
            if independent and at is not None and exact == {mid}:
                item["evidence"] = "independent_exact_kickoff"
                continue
            signature = (row["home_team"]["id"], row["away_team"]["id"], row.get("date"))
            status = (
                "duplicate_schedule_conflict"
                if pair_dates[signature] > 1
                else "multiple_source_matches"
            )
            result[mid] = {"status": status, "candidate": item["canonical"]}
    return result


async def discover(
    football: "FootballService",
    adapter: PitchBulkClient,
    seasons: tuple[str, ...],
) -> dict[tuple[str, str], Payload]:
    snapshots: dict[tuple[str, str], Payload] = {}
    existing = cached_listings(football)
    for season in seasons:
        catalog = await adapter.catalog(season)
        for competition in football.enabled:
            league = catalog.get(competition)
            if league is None:
                continue
            snapshots[competition, season] = await refresh_listing(
                football,
                adapter,
                competition,
                season,
                league,
                existing.get((competition, season)),
            )
    now = datetime.now(UTC)
    with football.repository.sessions.begin() as db:
        ResearchStore.put(
            db,
            f"pitch-refresh:{now.isoformat()}:{','.join(seasons)}",
            "pitch_refresh",
            {
                "seasons": list(seasons),
                "scopes": [f"{league}:{season}" for league, season in snapshots],
                "requests": adapter.attempts,
            },
            now,
        )
    return snapshots


async def refresh_listing(
    football: "FootballService",
    adapter: PitchBulkClient,
    competition: str,
    season: str,
    league: str,
    previous: Payload | None,
) -> Payload:
    endpoint = f"/leagues/{league}/matches"
    data = await adapter.read(endpoint, {"season": pitch_season(season), "status": "all"})
    metadata = data.get("league") if isinstance(data, dict) else None
    if not isinstance(metadata, dict) or (metadata.get("id"), metadata.get("season")) != (
        league,
        pitch_season(season),
    ):
        raise ProviderFault("pitch_scope_mismatch")
    rows = data.get("matches")
    if not isinstance(rows, list) or len(rows) > 800:
        raise ProviderFault("pitch_listing_invalid")
    source: Payload = {
        "competition": competition,
        "season": season,
        "league": league,
        "fixtures": rows,
        "mapping": reconcile_listing(rows, football.records(season, competition)),
        "endpoint": endpoint,
    }
    if source != previous:
        now = datetime.now(UTC)
        with football.repository.sessions.begin() as db:
            ResearchStore.put(
                db,
                f"pitch-list:{competition}:{season}:{now.isoformat()}",
                "pitch_listing",
                source,
                now,
            )
    return source


def due_listings(
    football: "FootballService",
    snapshots: dict[tuple[str, str], Payload],
    now: datetime,
) -> list[tuple[str, str]]:
    from agentcore.domains.football.daily.service import audited_matches

    with football.repository.sessions() as db:
        awaiting = {
            match.fixture: match.competition
            for _, match in audited_matches(db, now)
            if match.kickoff
            and match.probabilities
            and now - timedelta(days=2) <= match.kickoff <= now - timedelta(minutes=105)
        }
        refreshed = {
            (str(entry.data.get("competition")), str(entry.data.get("season")))
            for entry in db.scalars(
                select(ResearchRow).where(
                    ResearchRow.kind == "pitch_outcome_refresh",
                    ResearchRow.created_at > now - timedelta(minutes=25),
                )
            )
        }
    due = []
    for scope, snapshot in snapshots.items():
        if scope in refreshed or scope[0] not in awaiting.values() or scope[1] != football.current:
            continue
        fixtures = snapshot.get("fixtures")
        if not isinstance(fixtures, list):
            continue
        mappings = unique_links([snapshot])
        if any(
            isinstance(row, dict)
            and mappings.get(str(row.get("id"))) in awaiting
            and row.get("status") not in {"finished", "cancelled", "postponed"}
            for row in fixtures
        ):
            due.append(scope)
    return due


async def refresh_overdue(
    football: "FootballService",
    adapter: PitchBulkClient,
    snapshots: dict[tuple[str, str], Payload],
    maximum: int,
) -> None:
    now = datetime.now(UTC)
    for competition, season in due_listings(football, snapshots, now)[:maximum]:
        scope = (competition, season)
        snapshot = snapshots[scope]
        league = source_id(snapshot.get("league"), "l")
        if not league or adapter.stop_reason:
            continue
        before = adapter.attempts
        status = "observed"
        try:
            snapshots[scope] = await refresh_listing(football, adapter, *scope, league, snapshot)
        except ProviderFault as error:
            status = str(error)
        with football.repository.sessions.begin() as db:
            ResearchStore.put(
                db,
                f"pitch-outcome-refresh:{competition}:{season}:{now.isoformat()}",
                "pitch_outcome_refresh",
                {
                    "competition": competition,
                    "season": season,
                    "status": status,
                    "requests": adapter.attempts - before,
                },
                datetime.now(UTC),
            )


def normalize_detail(field: str, data: Any) -> Any:
    if field != "lineups" or not isinstance(data, dict):
        return data
    groups: dict[str, dict[str, Any]] = {"confirmed": {}, "predicted": {}, "unverified": {}}
    for side in ("home", "away"):
        value = data.get(side)
        if isinstance(value, dict):
            flag = value.get("confirmed")
            kind = "confirmed" if flag is True else "predicted" if flag is False else "unverified"
            groups[kind][side] = value
    return {"match_id": data.get("match_id"), **groups}


def work_items(snapshots: dict[tuple[str, str], Payload]) -> list[tuple[str, str, str, str, str]]:
    """Interleave seasons and leagues, then take the cheapest bulk families first."""
    groups: list[list[tuple[str, str, str, str, str]]] = []
    for (competition, season), payload in snapshots.items():
        rows = payload["fixtures"]
        assert isinstance(rows, list)
        seen: set[str] = set()
        group = []
        typed_rows = [row for row in rows if isinstance(row, dict)]
        for row in sorted(
            typed_rows, key=lambda item: str(item.get("time_utc") or ""), reverse=True
        ):
            mid = source_id(row.get("id"), "m")
            if mid and mid not in seen and row.get("status") == "finished":
                group.append((competition, season, mid, str(row.get("time_utc") or ""), "finished"))
                seen.add(mid)
        groups.append(group)
    return [item for pair in zip_longest(*groups) for item in pair if item is not None]


def cached_listings(
    football: "FootballService", as_of: datetime | None = None
) -> dict[tuple[str, str], Payload]:
    competition, season = (ResearchRow.data[field].astext for field in ("competition", "season"))
    rank = func.row_number().over(
        partition_by=(competition, season),
        order_by=(ResearchRow.created_at.desc(), ResearchRow.key.desc()),
    )
    query = select(ResearchRow.data, rank.label("rank")).where(ResearchRow.kind == "pitch_listing")
    if as_of is not None:
        query = query.where(ResearchRow.created_at <= as_of)
    ranked = query.subquery()
    with football.repository.sessions() as db:
        return {
            (str(data["competition"]), str(data["season"])): data
            for data in db.scalars(select(ranked.c.data).where(ranked.c.rank == 1))
        }


def unique_links(listings: Iterable[Payload]) -> dict[str, str]:
    """Use a bijection across the selected source listings, including outside queried targets."""
    providers: dict[str, set[str]] = defaultdict(set)
    canonicals: dict[str, set[str]] = defaultdict(set)
    for listing in listings:
        mapping = listing.get("mapping")
        if not isinstance(mapping, dict):
            continue
        for match, decision in mapping.items():
            if not isinstance(decision, dict) or decision.get("status") != "matched":
                continue
            canonical = decision.get("canonical")
            if isinstance(canonical, str) and re.fullmatch(r"[a-f0-9]{64}", canonical):
                providers[match].add(canonical)
                canonicals[canonical].add(match)
    return {
        match: canonical
        for match, targets in providers.items()
        if len(targets) == 1
        for canonical in targets
        if len(canonicals[canonical]) == 1
    }


def corroborated_kickoffs(football: "FootballService", cutoff: datetime) -> dict[str, datetime]:
    with football.repository.sessions() as db:
        refreshes = db.scalars(
            select(ResearchRow.data).where(
                ResearchRow.kind == "pitch_refresh",
                ResearchRow.created_at <= cutoff,
                ResearchRow.created_at > cutoff - CURRENT_LISTING_MAX_AGE,
            )
        )
        scopes = {
            scope
            for payload in refreshes
            if isinstance(keys := payload.get("scopes"), list)
            for scope in keys
            if isinstance(scope, str)
        }
    if not scopes:
        return {}
    listings = cached_listings(football, cutoff)
    links = unique_links(listings.values())
    return {
        links[provider]: at
        for (league, season), payload in listings.items()
        if season == football.current
        and f"{league}:{season}" in scopes
        and isinstance(rows := payload.get("fixtures"), list)
        for row in rows
        if isinstance(row, dict)
        and row.get("status") == "not_started"
        and isinstance(provider := row.get("id"), str)
        and provider in links
        and (at := kickoff(row.get("time_utc"))) is not None
        and at > cutoff
    }


def statistics_match_count(football: "FootballService") -> int:
    """Count current-season provider matches with verified match statistics."""
    with football.repository.sessions() as db:
        count = db.scalar(
            select(func.count(ResearchRow.data["match"].astext.distinct())).where(
                ResearchRow.kind == "pitch_detail",
                ResearchRow.data["season"].astext == football.current,
                ResearchRow.data["competition"].astext.in_(football.enabled),
                ResearchRow.data["field"].astext == "stats",
                ResearchRow.data["status"].astext == "observed",
            )
        )
    return count or 0


def detail_metadata(
    football: "FootballService", *, measure_fields: bool = True, include_time: bool = False
) -> list[dict[str, Any]]:
    fields = [
        "detail.match",
        "detail.field",
        "detail.fixture_state",
        "detail.competition",
        "detail.season",
        "detail.status",
    ]
    if include_time:
        fields.append("receipt.created_at")
    if measure_fields:
        fields.extend(
            (
                """CASE WHEN detail.field='shots' THEN COALESCE(jsonb_path_exists(detail.data,
                '$.periods[*].shots[*].expected_goals ? (@.type() == "number")'), false)
                ELSE false END AS has_xg""",
                """CASE WHEN detail.field='lineups'
                AND jsonb_typeof(detail.data#>'{confirmed,home,starters}') = 'array'
                AND jsonb_typeof(detail.data#>'{confirmed,away,starters}') = 'array'
            THEN jsonb_array_length(detail.data#>'{confirmed,home,starters}') = 11
                AND jsonb_array_length(detail.data#>'{confirmed,away,starters}') = 11
            ELSE false END AS confirmed_lineup""",
            )
        )
    # Project all metadata in one pass through the compressed provider record.
    body = ", data jsonb" if measure_fields else ""
    query = text(f"""
        SELECT {", ".join(fields)}
        FROM football.research receipt
        CROSS JOIN LATERAL jsonb_to_record(receipt.data) AS detail(
            match text, field text, fixture_state text, competition text, season text, status text
            {body}
        )
        WHERE receipt.kind='pitch_detail'
    """)
    with football.repository.sessions() as db:
        return [dict(row) for row in db.execute(query).mappings()]


def incremental_lineups(
    snapshots: dict[tuple[str, str], Payload], now: datetime
) -> list[tuple[str, str, str, str, str]]:
    updates = []
    for (competition, season), payload in snapshots.items():
        rows, mapping = payload["fixtures"], payload["mapping"]
        assert isinstance(rows, list) and isinstance(mapping, dict)
        for row in rows:
            if not isinstance(row, dict) or row.get("status") != "not_started":
                continue
            mid, at = row.get("id"), kickoff(row.get("time_utc"))
            decision = mapping.get(str(mid))
            if (
                isinstance(mid, str)
                and at
                and now < at <= now + timedelta(hours=2)
                and isinstance(decision, dict)
                and decision["status"] == "matched"
            ):
                window = now.replace(minute=0, second=0, microsecond=0).isoformat()
                updates.append((competition, season, mid, f"{at.isoformat()}:{window}", "lineups"))
    return updates


async def collect(
    football: "FootballService",
    adapter: PitchBulkClient,
    snapshots: dict[tuple[str, str], Payload],
    maximum: int,
) -> dict[str, Any]:
    done = {
        (row["match"], row["field"], row["fixture_state"])
        for row in detail_metadata(football, measure_fields=False)
    }
    matches = work_items(snapshots)
    linked = unique_links(snapshots.values())
    pending = [
        (competition, season, match, state, field)
        for competition, season, match, state, _ in matches
        for field in (*CORE, *EXTRA)
        if (match, field, state) not in done
    ]
    upcoming = [
        item
        for item in incremental_lineups(snapshots, datetime.now(UTC))
        if (item[2], item[4], item[3]) not in done
    ]
    upcoming_keys = {(match, field, state) for _, _, match, state, field in upcoming}
    # Favor labels usable in research. Keep progressing through other core data and
    # preserve source-only records for reconciliation and later event experiments.
    priority_stats = [item for item in pending if item[2] in linked and item[-1] == "stats"]
    has_stats = {match for match, field, _ in done if field == "stats"}
    other = sorted(
        (item for item in pending if item[2] not in linked or item[-1] != "stats"),
        key=lambda item: (item[-1] in EXTRA, item[2] not in linked, item[2] not in has_stats),
    )
    # Complete contiguous recent match detail while continuing to extend the statistics frontier.
    pending = upcoming + [
        item for pair in zip_longest(priority_stats, other) for item in pair if item is not None
    ]
    now = datetime.now(UTC)
    recent_outcomes = [
        item
        for item in pending
        if item[0] in football.enabled
        and item[2] in linked
        and item[-1] in OUTCOME_FIELDS
        and (at := kickoff(item[3])) is not None
        and now - timedelta(days=2) <= at < now
    ][:30]
    retry = outcome_retries(football, matches, linked, now)
    urgent = set(recent_outcomes) | set(retry)
    pending = list(dict.fromkeys(recent_outcomes + retry)) + [
        item for item in pending if item not in urgent
    ]
    remaining = max(0, maximum - adapter.attempts)
    profile_reserve = min(50, remaining // 10)
    selected = pending[: remaining - profile_reserve]
    counters: Counter[str] = Counter()
    stop_codes = {
        "http_401",
        "http_403",
        "http_429",
        "free_quota_unverified",
        "remote_quota_reserve",
        "daily_budget_exhausted",
    }
    for index in range(0, len(selected), 6):
        if adapter.stop_reason:
            break

        async def fetch(item: DetailWork) -> None:
            competition, season, match, state, field = item
            path = f"/matches/{match}" + (f"/{field}" if field != "detail" else "")
            try:
                data = await adapter.read(path, {})
                status = "observed" if data else "unavailable"
            except ProviderFault as error:
                reason = str(error)
                counters[reason] += 1
                if reason in stop_codes:
                    adapter.stop_reason = reason
                if reason != "http_404":
                    return
                data, status = None, "unavailable"
            payload: Payload = {
                "competition": competition,
                "season": season,
                "match": match,
                "field": field,
                "fixture_state": state,
                "phase": "post_match"
                if (match, field, state) not in upcoming_keys
                else "pre_match",
                "schema": "pitchapi-v1",
                "endpoint": path,
                "status": status,
                "publication_at": None,
                "data": normalize_detail(field, data),
            }
            retrieved = datetime.now(UTC)
            with football.repository.sessions.begin() as db:
                record(
                    db,
                    f"pitch-detail:{match}:{field.replace('/', '-')}",
                    "pitch_detail",
                    payload,
                    retrieved,
                )
                if item in retry:
                    record(
                        db,
                        f"pitch-outcome-retry:{match}:{field}",
                        "pitch_outcome_retry",
                        {"match": match, "field": field, "fetched_at": retrieved.isoformat()},
                        retrieved,
                    )
            counters[status] += 1

        await asyncio.gather(*(fetch(item) for item in selected[index : index + 6]))
    if not adapter.stop_reason and adapter.attempts < maximum:
        await profiles(football, adapter, snapshots, maximum, counters)
    return {
        "finished_matches": len(matches),
        "pending_at_start": len(pending),
        "targeted": len(selected),
        "observations": dict(counters),
    }


def outcome_retries(
    football: "FootballService",
    matches: list[DetailWork],
    linked: dict[str, str],
    now: datetime,
) -> list[DetailWork]:
    """Recheck recent empty or incomplete results with the shared acquisition budget."""
    from agentcore.domains.football.daily.advanced import KEYS, regulation_statistics

    recent = {
        item[2]: item
        for item in matches
        if item[0] in football.enabled
        and item[2] in linked
        and (start := kickoff(item[3])) is not None
        and now - OUTCOME_RETRY_AGE <= start < now
    }
    if not recent:
        return []
    repository = football.repository
    mid, field = (ResearchRow.data[name].astext for name in ("match", "field"))
    with repository.sessions() as db:
        details = {
            (str(row.data["match"]), str(row.data["field"])): row
            for row in db.scalars(
                select(ResearchRow)
                .where(
                    ResearchRow.kind == "pitch_detail",
                    mid.in_(recent),
                    field.in_(OUTCOME_FIELDS),
                    ResearchRow.data["phase"].astext.is_distinct_from("pre_match"),
                )
                .ext(distinct_on(mid, field))
                .order_by(mid, field, ResearchRow.created_at.desc(), ResearchRow.key)
            )
        }
        attempts = {
            (match, kind): stamp
            for match, kind, stamp in db.execute(
                select(mid, field, func.max(ResearchRow.created_at))
                .where(ResearchRow.kind == "pitch_outcome_retry", mid.in_(recent))
                .group_by(mid, field)
            )
        }
        fixtures = {
            row.identity: Fixture.model_validate(row.payload)
            for row in db.scalars(
                repository.current(ObservationRow.identity.in_({linked[mid] for mid in recent}))
            )
        }
    overdue: list[tuple[datetime, DetailWork]] = []
    for (match, field_name), row in details.items():
        checked = max(row.created_at, attempts.get((match, field_name), row.created_at))
        if checked > now - OUTCOME_RETRY_DELAY:
            continue
        item = recent[match]
        data = row.data.get("data")
        fixture = fixtures.get(linked[match])
        if row.data.get("status") == "observed" and data:
            if field_name != "stats" or fixture is None:
                continue
            counts, _, _ = regulation_statistics(data, fixture)
            if set(KEYS.values()) <= counts.keys():
                continue
        overdue.append((checked, (*item[:4], field_name)))
    return [item for _, item in sorted(overdue)[:12]]


def profile_ids(
    football: "FootballService", snapshots: dict[tuple[str, str], Payload]
) -> dict[str, set[str]]:
    teams: set[str] = set()
    for payload in snapshots.values():
        rows = payload["fixtures"]
        assert isinstance(rows, list)
        for row in rows:
            if not isinstance(row, dict):
                continue
            for side in ("home_team", "away_team"):
                ref = row.get(side)
                if isinstance(ref, dict) and (tid := source_id(ref.get("id"), "t")):
                    teams.add(tid)
    with football.repository.sessions() as db:
        players = db.scalars(
            text("""
            SELECT DISTINCT p->'player'->>'id'
            FROM football.research r
            CROSS JOIN LATERAL jsonb_array_elements(
                CASE WHEN jsonb_typeof(r.data->'data')='array' THEN r.data->'data'
                ELSE '[]'::jsonb END
            ) p
            WHERE r.kind='pitch_detail' AND r.data->>'field'='players'
              AND p->'player'->>'id' IS NOT NULL
        """)
        ).all()
    return {"teams": teams, "players": {pid for p in players if (pid := source_id(p, "p"))}}


async def profiles(
    football: "FootballService",
    adapter: PitchBulkClient,
    snapshots: dict[tuple[str, str], Payload],
    maximum: int,
    counters: Counter[str],
) -> None:
    existing = {
        (row.data["entity"], row.data["source_id"]) for row in read_rows(football, "pitch_profile")
    }
    for entity, ids in profile_ids(football, snapshots).items():
        for identifier in sorted(ids):
            if adapter.stop_reason or adapter.attempts >= maximum:
                return
            if (entity, identifier) in existing:
                continue
            path = f"/{entity}/{identifier}"
            try:
                data = await adapter.read(path, {})
            except ProviderFault as error:
                counters[str(error)] += 1
                if str(error) != "http_404":
                    return
                data = None
            if data is not None and (not isinstance(data, dict) or data.get("id") != identifier):
                counters["invalid_profile_scope"] += 1
                continue
            now = datetime.now(UTC)
            with football.repository.sessions.begin() as db:
                record(
                    db,
                    f"pitch-profile:{entity}:{identifier}",
                    "pitch_profile",
                    {
                        "entity": entity,
                        "source_id": identifier,
                        "endpoint": path,
                        "status": "observed" if data else "unavailable",
                        "data": data,
                        "publication_at": None,
                    },
                    now,
                )
            counters["profile_checked"] += 1


async def pitch_bulk(
    football: "FootballService",
    *,
    maximum: int = 0,
    refresh: bool = False,
    incremental: bool = False,
    operation: UUID | None = None,
) -> dict[str, Any]:
    if not 0 <= maximum <= football.repository.pitch_limit - ROUTINE_RESERVE:
        raise ProviderFault("invalid_bulk_budget")
    try:
        key = read_private_key(Path(".agentcore/football-keys/pitchapi"))
    except ValueError:
        raise ProviderFault("credentials_unavailable") from None
    with football.repository.sessions() as guard:
        if not guard.scalar(text("SELECT pg_try_advisory_lock(913790439)")):
            return {"status": "busy"}
        try:
            async with httpx.AsyncClient(
                base_url="https://api.pitchapi.dev/v1/",
                timeout=12,
                trust_env=False,
                follow_redirects=False,
                headers={"X-API-KEY": key.get_secret_value(), "User-Agent": "AgentCore"},
                limits=httpx.Limits(max_connections=6, max_keepalive_connections=6),
            ) as client:
                adapter = PitchBulkClient(football.repository, client)
                try:
                    return await acquisition_pass(football, adapter, maximum, refresh, incremental)
                finally:
                    if operation is not None:
                        now = datetime.now(UTC)
                        with football.repository.sessions.begin() as db:
                            record(
                                db,
                                f"pitch-run:{operation}",
                                "pitch_run_receipt",
                                {
                                    "run": str(operation),
                                    "attempted_http": adapter.attempts,
                                    "http_failures": dict(adapter.failures),
                                    "provider_remaining": adapter.quota.get("x-quota-remaining"),
                                    "stop_reason": adapter.stop_reason,
                                },
                                now,
                            )
        finally:
            guard.execute(text("SELECT pg_advisory_unlock(913790439)"))


async def acquisition_pass(
    football: "FootballService",
    adapter: PitchBulkClient,
    maximum: int,
    refresh: bool,
    incremental: bool,
) -> dict[str, Any]:
    snapshots = cached_listings(football)
    complete = len(snapshots) == 2 * len(football.enabled)
    latest = read_rows(football, "pitch_refresh")
    stale = not latest or datetime.now(UTC) - latest[-1].created_at >= CURRENT_LISTING_MAX_AGE
    if refresh or not complete or (incremental and stale):
        seasons = (
            (football.current, football.history) if refresh or not complete else (football.current,)
        )
        required = len(seasons) * (len(football.enabled) + 1)
        if maximum and maximum < required:
            return {"status": "discovery_budget_too_small", "required": required}
        snapshots.update(await discover(football, adapter, seasons))
    elif incremental and maximum:
        await refresh_overdue(football, adapter, snapshots, min(4, maximum))
    plan = coverage(football, snapshots)
    result = await collect(football, adapter, snapshots, maximum) if maximum else {}
    links = persist_player_links(football) if maximum else {}
    return {
        "status": adapter.stop_reason or "ready",
        "player_links": links,
        "requests": adapter.attempts,
        "http_failures": dict(adapter.failures),
        "quota": adapter.quota,
        "plan": plan,
        **result,
    }


def coverage(
    football: "FootballService",
    snapshots: dict[tuple[str, str], Payload] | None = None,
) -> dict[str, Any]:
    snapshots = snapshots if snapshots is not None else cached_listings(football)
    detail = detail_metadata(football)
    group: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in detail:
        if row["status"] == "observed":
            competition, season, field = (
                str(row["competition"]),
                str(row["season"]),
                str(row["field"]),
            )
            identifier = str(row["match"])
            group[competition, season, field].add(identifier)
            if row["has_xg"]:
                group[competition, season, "xg"].add(identifier)
            if row["confirmed_lineup"]:
                group[competition, season, "confirmed_lineups"].add(identifier)
    scopes = {}
    for (competition, season), payload in snapshots.items():
        mapping = payload["mapping"]
        fixtures = payload["fixtures"]
        assert isinstance(mapping, dict) and isinstance(fixtures, list)
        reasons = Counter(value["status"] for value in mapping.values() if isinstance(value, dict))
        scopes[f"{competition}:{season}"] = {
            "source_rows": len(fixtures),
            "source_ids": len(mapping),
            "mapping": dict(reasons),
            "canonical": len(football.records(season, competition)),
            "details": {
                field: len(group[competition, season, field])
                for field in (*CORE, *EXTRA, "xg", "confirmed_lineups")
            },
        }
    finished = len(work_items(snapshots))
    ids = profile_ids(football, snapshots)
    return {
        "scopes": scopes,
        "detail_records": len(detail),
        "completed_source_matches": finished,
        "estimated_initial_core_requests": finished * len(CORE),
        "estimated_initial_optional_requests": finished * len(EXTRA),
        "profile_candidates": {key: len(value) for key, value in ids.items()},
        "profile_records": len(read_rows(football, "pitch_profile")),
        "missing_source_categories": KNOWN_UNAVAILABLE,
    }


def persist_player_links(football: "FootballService") -> dict[str, int]:
    """Link exact within-club names to previously reviewed current squad identities."""
    listings = cached_listings(football)
    team_targets: dict[str, set[str]] = defaultdict(set)
    for (_, season), listing in listings.items():
        if season != football.current:
            continue
        mapping = listing["mapping"]
        assert isinstance(mapping, dict)
        for decision in mapping.values():
            if isinstance(decision, dict) and isinstance(teams := decision.get("teams"), dict):
                for provider, canonical in teams.items():
                    team_targets[provider].add(str(canonical))
    squad_players: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in read_rows(football, "squad_snapshot"):
        if row.data["season"] != football.current:
            continue
        squads = row.data["squads"]
        assert isinstance(squads, list)
        for squad in squads:
            if not isinstance(squad, dict):
                continue
            info, players = squad["team"], squad["players"]
            if not isinstance(info, dict) or not isinstance(players, list):
                continue
            for player in players:
                if not isinstance(player, dict):
                    continue
                key = normalized_club(str(info["name"])), str(player["name"]).casefold().strip()
                squad_players[key].add(str(player["id"]))
    team_names = {
        club.id: normalized_club(club.name)
        for fixture in football.records()
        for club in (fixture.home, fixture.away)
    }
    targets: dict[str, set[str]] = defaultdict(set)
    with football.repository.sessions.begin() as db:
        rows = db.execute(
            text("""
            SELECT DISTINCT p->'player'->>'id', p->'player'->>'name', p->>'team_id'
            FROM football.research r
            CROSS JOIN LATERAL jsonb_array_elements(
                CASE WHEN jsonb_typeof(r.data->'data')='array' THEN r.data->'data'
                ELSE '[]'::jsonb END
            ) p
            WHERE r.kind='pitch_detail' AND r.data->>'field'='players'
              AND r.data->>'season'=:season AND p->'player'->>'id' IS NOT NULL
        """),
            {"season": football.current},
        )
        for player_id, name, team_id in rows:
            team_ids = team_targets.get(team_id, set())
            targets.setdefault(player_id, set())
            if len(team_ids) == 1 and name:
                club_name = team_names.get(next(iter(team_ids)), "")
                targets[player_id].update(
                    squad_players.get((club_name, name.casefold().strip()), set())
                )
        now = datetime.now(UTC)
        evidence: Payload = {
            "season": football.current,
            "method": "exact_name_within_verified_current_club",
            "players": {
                pid: {
                    "football_data_id": next(iter(ids)) if len(ids) == 1 else None,
                    "status": "matched" if len(ids) == 1 else "unresolved",
                }
                for pid, ids in sorted(targets.items())
            },
        }
        record(db, f"pitch-player-map:{football.current}", "pitch_player_map", evidence, now)
    return {"players": len(targets), "matched": sum(len(ids) == 1 for ids in targets.values())}


def recheck_mappings(football: "FootballService") -> dict[str, int]:
    changed = matched = before = 0
    stamp = datetime.now(UTC)
    with football.repository.sessions.begin() as db:
        if not db.scalar(text("SELECT pg_try_advisory_xact_lock(913790439)")):
            raise ProviderFault("pitch_ingestion_busy")
        for (competition, season), payload in cached_listings(football).items():
            rows, old = payload["fixtures"], payload["mapping"]
            assert isinstance(rows, list) and isinstance(old, dict)
            revised = reconcile_listing(rows, football.records(season, competition))
            before += sum(
                isinstance(item, dict) and item.get("status") == "matched" for item in old.values()
            )
            matched += sum(item["status"] == "matched" for item in revised.values())
            if revised != old:
                changed += 1
                ResearchStore.put(
                    db,
                    f"pitch-list:{competition}:{season}:{stamp.isoformat()}",
                    "pitch_listing",
                    {**payload, "mapping": revised},
                    stamp,
                )
    players = persist_player_links(football)
    return {
        "changed_scopes": changed,
        "matched_before": before,
        "matched_after": matched,
        "players_total": players["players"],
        "players_matched": players["matched"],
    }


async def scheduled_bulk(
    football: "FootballService",
    context: AgentContext,
    request: FootballInput,
) -> IngestionReport:
    context.require("football:pitch-acquire")
    from agentcore.domains.football.daily.outcomes import ingest_recent_outcomes, record_settlements
    from agentcore.domains.football.research.cup_calendar import refresh as cup_calendar
    from agentcore.domains.football.research.repair import recover_turkish_archive

    try:
        result = await pitch_bulk(football, maximum=220, incremental=True, operation=context.run_id)
    except ProviderFault as error:
        result = {"status": str(error)}
    cup = await cup_calendar(football)
    repair = (
        recover_turkish_archive(football, datetime.now(UTC)) if result["status"] == "ready" else {}
    )
    now = datetime.now(UTC)
    outcomes = ingest_recent_outcomes(football, now)
    settlements = record_settlements(football, now)
    return IngestionReport(
        title="PitchAPI veri alımı",
        status=str(result["status"]),
        competition="multi",
        season=football.current,
        observed=result.get("targeted", 0),
        lines=[
            f"DFB Pokal takvimi · {cup['state']} · {cup.get('fixtures', 0)} maç",
            f"PitchAPI · {result['status']} · HTTP {result.get('requests', 0)}",
            f"Kuyruk başlangıcı: {result.get('pending_at_start', 'bilinmiyor')}",
            f"Kota: {result.get('quota', {})}",
            f"Sonuç alımı {outcomes['updated']} · uyuşmazlık {outcomes['conflicts']} · "
            f"yeni maç sonucu {settlements['production']} · "
            f"güncellenen tahmin {settlements['snapshots']}",
            *(
                [f"Arşivden doğrulanan skor {repair['results']}, saat {repair['kickoffs']}"]
                if repair.get("records_changed")
                else []
            ),
        ],
    )


def match_evidence(
    football: "FootballService",
    canonical: str,
    as_of: datetime,
) -> dict[str, Payload]:
    return match_evidence_many(football, {canonical}, as_of).get(canonical, {})


def match_evidence_many(
    football: "FootballService",
    canonicals: set[str],
    as_of: datetime,
    *,
    fields: Collection[str] | None = None,
    observed_post_match: bool = False,
) -> dict[str, dict[str, Payload]]:
    if as_of.tzinfo is None or any(
        not re.fullmatch(r"[a-f0-9]{64}", value) for value in canonicals
    ):
        raise ValueError("Expected canonical match identifiers and aware cutoff")
    if not canonicals:
        return {}
    reverse = {
        provider: canonical
        for provider, canonical in unique_links(cached_listings(football, as_of).values()).items()
        if canonical in canonicals
    }
    if not reverse:
        return {}
    with football.repository.sessions() as db:
        query = (
            select(ResearchRow)
            .where(
                ResearchRow.kind == "pitch_detail",
                ResearchRow.created_at <= as_of,
                ResearchRow.data["match"].astext.in_(reverse),
            )
            .order_by(ResearchRow.created_at, ResearchRow.key)
            .execution_options(yield_per=100)
        )
        if fields is not None:
            query = query.where(ResearchRow.data["field"].astext.in_(fields))
        result: dict[str, dict[str, Payload]] = defaultdict(dict)
        for row in db.scalars(query):
            source_id = str(row.data["match"])
            phase = detail_phase(row.data, row.created_at)
            if observed_post_match and (
                phase != "post_match"
                or row.data.get("status") != "observed"
                or not row.data.get("data")
            ):
                continue
            result[reverse[source_id]][str(row.data["field"])] = {
                **row.data,
                "retrieved_at": row.created_at.isoformat(),
                "available_at": row.created_at.isoformat(),
                "phase": phase,
            }
        return dict(result)
