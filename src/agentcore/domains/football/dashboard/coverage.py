from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, text

from agentcore.dashboard.privacy import safe_json
from agentcore.dashboard.read import ReadStore, Sample
from agentcore.domains.football.dashboard.fixtures import CURRENT, Fixtures
from agentcore.domains.football.dashboard.research import latest
from agentcore.domains.football.pitch_bulk import (
    CORE,
    EXTRA,
    KNOWN_UNAVAILABLE,
    cached_listings,
    detail_metadata,
    finished_detail,
    unique_links,
    work_items,
)
from agentcore.domains.football.providers import ProviderFault
from agentcore.domains.football.repositories import UsageRow
from agentcore.domains.football.research.store import ResearchRow
from agentcore.domains.football.statpal_access import client_for as statpal_client
from agentcore.domains.football.statpal_lifecycle import status as statpal_status


def queue_counts(
    matches: Iterable[tuple[str, str, str, str, str]],
    fetched: set[tuple[str, str, str]],
) -> tuple[Counter[tuple[str, str]], Counter[tuple[str, str]]]:
    completed: Counter[tuple[str, str]] = Counter()
    pending: Counter[tuple[str, str]] = Counter()
    # The acquisition checkpoints are keyed by the source fixture timestamp.
    for league, season, match, timestamp, _ in matches:
        for field in (*CORE, *EXTRA):
            bucket = completed if (match, field, timestamp) in fetched else pending
            bucket[league, season] += 1
    return completed, pending


class Coverage:
    def __init__(self, store: ReadStore, fixtures: Fixtures) -> None:
        self.store, self.fixtures = store, fixtures
        self.cache: Sample[dict[str, Any]] = Sample(60)

    def snapshot(self, competition: str | None, season: str | None) -> dict[str, Any]:
        data = self.cache.get(self._sample)
        return data | {
            key: [
                row
                for row in data[key]
                if (not competition or row.get("competition") == competition)
                and (not season or row.get("season") == season)
            ]
            for key in ("canonical", "pitch", "sources")
        }

    def _sample(self) -> dict[str, Any]:
        now, football = datetime.now(UTC), self.fixtures.football
        try:
            trial = statpal_client(football.repository.sessions).trial
        except ProviderFault:
            trial = None
        with self.store.snapshot() as db:
            statpal = statpal_status(
                db, now, trial, football.statpal_seasons, tuple(football.enabled)
            )
            params = {"scope": self.fixtures.scope, "competition": None, "season": None}
            canonical = [
                dict(row)
                for row in db.execute(
                    text(f"""
                SELECT competition, season, count(*) AS fixtures,
                  count(*) FILTER (WHERE payload->>'status'='finished') AS completed,
                  count(*) FILTER (WHERE payload->>'kickoff' IS NOT NULL) AS kickoff,
                  count(*) FILTER (WHERE jsonb_typeof(payload->'result')='object') AS results,
                  count(*) FILTER (WHERE jsonb_typeof(payload->'result'->'half_time')='array') AS
                      half_time,
                  count(*) FILTER (WHERE jsonb_typeof(payload->'statistics')='object') AS
                      canonical_stats,
                  max(observed_at) AS last_at
                FROM ({CURRENT}) f GROUP BY competition, season ORDER BY competition, season DESC
            """),
                    params,
                ).mappings()
            ]
            recent = latest(db, "coverage_matrix")
            sources = recent.data.get("rows", []) if recent else []
            receipts = [
                dict(row)
                for row in db.execute(
                    text("""
                SELECT key, created_at, data->>'run' AS run, data->'attempted_http' AS attempted,
                       data->'provider_remaining' AS provider_remaining,
                       data->>'stop_reason' AS stop_reason
                FROM football.research WHERE kind='pitch_run_receipt'
                ORDER BY created_at DESC, key DESC LIMIT 30
            """)
                ).mappings()
            ]
            quota = [
                dict(row)
                for row in db.execute(
                    select(
                        UsageRow.provider,
                        UsageRow.day,
                        UsageRow.requests,
                        UsageRow.last_at,
                    )
                    .order_by(UsageRow.day.desc(), UsageRow.provider)
                    .limit(100)
                ).mappings()
            ]
            audits = (
                db.execute(
                    text("""
                SELECT kind, count(*) AS count, max(created_at) AS last_at
                FROM football.research WHERE kind IN (
                  'outcome_conflict','reconciliation','pitch_history_recovery','fixture_recovery','audit')
                GROUP BY kind
            """)
                )
                .mappings()
                .all()
            )
            last_stats = db.execute(
                select(
                    ResearchRow.data["competition"].astext.label("competition"),
                    ResearchRow.data["season"].astext.label("season"),
                    ResearchRow.data["status"].astext.label("status"),
                    ResearchRow.created_at,
                )
                .where(ResearchRow.kind == "pitch_detail")
                .order_by(ResearchRow.created_at.desc())
                .limit(1)
            ).first()
        listing = cached_listings(football, now)
        details = detail_metadata(football, include_time=True)
        canonical_links = unique_links(listing.values())
        data: dict[tuple[str, str], dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        fetched = set()
        for item in details:
            match, field = item["match"], item["field"]
            scope = item["competition"], item["season"]
            fetched.add((match, field, item["fixture_state"]))
            if item["status"] != "observed":
                data[scope]["unavailable_details"].add(f"{match}:{field}")
                continue
            data[scope][field].add(match)
            if match in canonical_links and finished_detail(
                item["fixture_state"], item["created_at"]
            ):
                data[scope][f"canonical_{field}"].add(canonical_links[match])
            if item["has_xg"]:
                data[scope]["xg"].add(match)
            if item["confirmed_lineup"]:
                data[scope]["confirmed_lineups"].add(match)
        completed, backlog = queue_counts(work_items(listing), fetched)
        pitch = []
        for (league, season), row in sorted(listing.items()):
            mapping = row.get("mapping")
            reasons = (
                Counter(
                    value.get("status", "unknown")
                    for value in mapping.values()
                    if isinstance(value, dict)
                )
                if isinstance(mapping, dict)
                else {}
            )
            pitch.append(
                {
                    "competition": league,
                    "season": season,
                    "details": {key: len(value) for key, value in data[league, season].items()},
                    "mapping": dict(reasons),
                    "completed": completed[league, season],
                    "pending": backlog[league, season],
                }
            )
        return {
            "at": now,
            "competitions": self.fixtures.competitions,
            "canonical": canonical,
            "sources": [row for row in sources if isinstance(row, dict)]
            if isinstance(sources, list)
            else [],
            "source_report_at": recent.created_at if recent else None,
            "pitch": pitch,
            "statpal": statpal,
            "receipts": receipts,
            "quota": quota,
            "quota_utc": True,
            "pitch_local_limit": football.repository.pitch_limit,
            "quality": [dict(row) for row in audits],
            "pitch_last_observation": dict(last_stats._mapping) if last_stats else None,
            "unavailable": safe_json(KNOWN_UNAVAILABLE),
        }
