from collections import Counter, defaultdict
from datetime import UTC, datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import Field
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.orm import Session

from agentcore.dashboard.contracts import ZONE, Period
from agentcore.dashboard.read import ReadStore, utc_range
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.evaluation import Settlement, current_evaluations
from agentcore.domains.football.daily.evaluation_metrics import (
    Sample,
    independent,
    metrics,
    paired,
    samples,
)
from agentcore.domains.football.daily.forecast_reports import (
    KIND,
    ForecastReport,
    available_reports,
)
from agentcore.domains.football.dashboard.fixtures import Fixtures
from agentcore.domains.football.dashboard.research import latest
from agentcore.domains.football.repositories import ObservationRow
from agentcore.domains.football.research.store import ResearchRow
from agentcore.services.runs import NotFound


class PerformanceQuery(Period):
    competition: str | None = Field(default=None, max_length=64)
    model: str | None = Field(default=None, max_length=160)
    category: str = Field(default="result", max_length=80)
    population: Literal["fixtures", "snapshots"] = "fixtures"
    report: str | None = Field(default=None, max_length=160)
    page: int = Field(default=1, ge=1, le=10_000)


def breakdown(
    entries: list[Sample], *, days: bool = False, leagues: bool = False
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[Sample]] = defaultdict(list)
    for item in entries:
        match = item.snapshot
        day = (match.kickoff or match.forecast_at).astimezone(ZoneInfo(ZONE)).date().isoformat()
        groups[item.model, day if days else match.competition if leagues else ""].append(item)
    return [
        {
            "model": model,
            "version": rows[0].evaluation.version,
            "lane": rows[0].evaluation.lane,
            "operation": rows[0].evaluation.operation,
            "day": group if days else None,
            "competition": group if leagues else None,
            **metrics(rows),
        }
        for (model, group), rows in sorted(groups.items())
    ]


class Performance:
    def __init__(self, store: ReadStore, fixtures: Fixtures) -> None:
        self.store, self.fixtures = store, fixtures

    def report(self, opts: PerformanceQuery) -> dict[str, Any]:
        now = datetime.now(UTC)
        start, end = utc_range(opts)
        with self.store.snapshot() as db:
            selected = None
            if opts.report:
                saved = db.get(ResearchRow, opts.report)
                if saved is None or saved.kind != KIND:
                    raise NotFound("Forecast report not found")
                selected = ForecastReport.model_validate(saved.data)
            rows = current_evaluations(
                db,
                forecast=selected.forecast if selected else None,
                start=None if selected else start,
                end=None if selected else end,
                competition=opts.competition,
            )
            allowed = set(selected.fixtures) if selected else None
            records = [
                Settlement.model_validate(row.data)
                for row in rows
                if allowed is None or row.data["fixture"] in allowed
            ]
            all_entries = samples(records, opts.category)
            chosen = samples(records, opts.category, opts.model) if opts.model else all_entries
            unique = independent(chosen)
            paired_models = paired(all_entries)
            if opts.model:
                paired_models = [
                    pair for pair in paired_models if opts.model in {pair["model"], pair["version"]}
                ]
            archive = latest(db, "daily_performance")
            reports = available_reports(db)
            detail = (
                self.snapshot_page(db, chosen, opts.page)
                if opts.population == "snapshots"
                else None
            )
        ranks = {"unavailable": 0, "pending": 1, "settled": 2}
        states: dict[str, str] = {}
        for row in unique:
            state = row.evaluation.state
            if ranks[state] >= ranks.get(states.get(row.snapshot.fixture, ""), -1):
                states[row.snapshot.fixture] = state
        if selected:
            fixtures = (
                len({row.fixture for row in records})
                if opts.competition
                else len(selected.fixtures)
            )
        else:
            fixtures = self.fixtures.canonical_total(opts, opts.competition)
        return {
            "as_of": now,
            "report_at": archive.created_at if archive else None,
            "category": opts.category,
            "population": opts.population,
            "selected_report": selected,
            "reports": reports,
            "fixtures": fixtures,
            "evaluated": len(states),
            "states": dict(Counter(states.values())),
            "unavailable": max(0, fixtures - len(states)),
            "coverage": len(states) / fixtures if fixtures else None,
            "totals": breakdown(unique),
            "breakdown": breakdown(unique, leagues=True),
            "timeline": breakdown(unique, days=True),
            "paired": paired_models,
            "snapshots": detail,
            "events": sorted({entry.event for record in records for entry in record.evaluations}),
        }

    @staticmethod
    def snapshot_page(db: Session, entries: list[Sample], page: int) -> dict[str, Any]:
        size = 25
        order = sorted(
            entries,
            key=lambda row: (row.snapshot.forecast_at, row.snapshot.fixture, row.model),
            reverse=True,
        )
        visible = order[(page - 1) * size : page * size]
        names = {
            row.identity: (fixture.home.name, fixture.away.name)
            for row in db.scalars(
                select(ObservationRow)
                .where(ObservationRow.identity.in_({item.snapshot.fixture for item in visible}))
                .ext(distinct_on(ObservationRow.identity))
                .order_by(ObservationRow.identity, ObservationRow.revision.desc())
            )
            for fixture in [Fixture.model_validate(row.payload)]
        }
        return {
            "total": len(entries),
            "page": page,
            "size": size,
            "items": [
                {
                    **row.evaluation.model_dump(mode="json"),
                    "fixture": row.snapshot.fixture,
                    "forecast": row.snapshot.forecast,
                    "forecast_at": row.snapshot.forecast_at,
                    "teams": names.get(row.snapshot.fixture),
                    "model": row.model,
                }
                for row in visible
            ],
        }
