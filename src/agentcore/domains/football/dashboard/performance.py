from collections import Counter, defaultdict
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import Field
from sqlalchemy import select

from agentcore.dashboard.contracts import ZONE, Period
from agentcore.dashboard.read import ReadStore, utc_range
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.math import score, targets
from agentcore.domains.football.daily.outcomes import official_settlements
from agentcore.domains.football.daily.service import DailyMatch, DailyRun, audited_matches
from agentcore.domains.football.dashboard.fixtures import Fixtures
from agentcore.domains.football.dashboard.research import latest
from agentcore.domains.football.repositories import ObservationRow
from agentcore.domains.football.research.events import actual_goal_event
from agentcore.domains.football.research.factor_performance import score_research


class PerformanceQuery(Period):
    competition: str | None = Field(default=None, max_length=64)
    model: str | None = Field(default=None, max_length=160)
    category: str = Field(default="result", max_length=80)


def within(value: datetime, low: datetime | None, high: datetime | None) -> bool:
    return (low is None or value >= low) and (high is None or value < high)


def identity(match: DailyMatch) -> tuple[str, str]:
    candidate = match.comparison.challenger if match.comparison else None
    return (
        (candidate.identity.version, f"factor-challenger:{candidate.identity.artifact}")
        if candidate
        else (match.model, "reference")
    )


def scores(rows: list[tuple[list[float], int]]) -> dict[str, Any] | None:
    return score(rows).model_dump(mode="json") if rows else None


class Performance:
    def __init__(self, store: ReadStore, fixtures: Fixtures) -> None:
        self.store, self.fixtures = store, fixtures

    def report(self, opts: PerformanceQuery) -> dict[str, Any]:
        now, (low, high) = datetime.now(UTC), utc_range(opts)
        with self.store.snapshot() as db:
            settlement = official_settlements(db, now)
            listed = [
                (run, match)
                for run, match in audited_matches(db, now)
                if within(match.kickoff or run.start, low, high)
                and (not opts.competition or match.competition == opts.competition)
                and (not opts.model or opts.model == "reference" or opts.model in identity(match))
            ]
            rows = db.scalars(
                select(ObservationRow)
                .where(
                    ObservationRow.identity.in_({match.fixture for _, match in listed}),
                )
                .distinct(ObservationRow.identity)
                .order_by(ObservationRow.identity, ObservationRow.revision.desc())
            )
            actual = {row.identity: Fixture.model_validate(row.payload) for row in rows}
            archive = latest(db, "daily_performance")
            last_report = archive.created_at if archive else None
        first: dict[str, tuple[DailyRun, DailyMatch]] = {}
        for run, match in listed:
            saved = settlement.get(match.fixture)
            if match.fixture not in first or saved and run.record_key == saved.forecast:
                first[match.fixture] = run, match

        grouped: dict[tuple[str, str, str], list[tuple[list[float], int]]] = defaultdict(list)
        trend: dict[tuple[str, str], list[tuple[list[float], int]]] = defaultdict(list)
        states: Counter[str] = Counter()
        for key, (run, match) in first.items():
            saved = settlement.get(key)
            if not match.probabilities:
                states["abstained"] += 1
                continue
            if not saved or saved.forecast != run.record_key:
                states["pending"] += 1
                continue
            states["settled"] += 1
            comparison = match.comparison
            challenger = comparison.challenger if comparison else None
            name = opts.category
            reference_distribution = match.probabilities.get(name)
            observed = targets(*saved.score).get(name)
            if challenger and name in challenger.definitions:
                observed = actual_goal_event(challenger.definitions[name], *saved.score)
                if comparison:
                    reference_distribution = comparison.reference.probabilities.get(name)
            if observed is None:
                continue
            day = saved.kickoff.astimezone(ZoneInfo(ZONE)).date().isoformat()
            if reference_distribution:
                grouped["reference", match.competition, name].append(
                    (reference_distribution, observed)
                )
                trend[day, "reference"].append((reference_distribution, observed))
            if (
                opts.model != "reference"
                and challenger
                and (distribution := challenger.probabilities.get(name))
            ):
                model_key = identity(match)[1]
                grouped[model_key, match.competition, name].append((distribution, observed))
                trend[day, model_key].append((distribution, observed))
        series = [
            {"day": key[0], "model": key[1], **(scores(values) or {})}
            for key, values in sorted(trend.items())
        ]
        metrics = [
            {
                "model": model,
                "competition": competition,
                "category": category,
                **(scores(values) or {}),
            }
            for (model, competition, category), values in sorted(grouped.items())
        ]
        number_by_model = defaultdict(list)
        for (key, _, _), values in grouped.items():
            number_by_model[key].extend(values)
        totals = [
            {
                "model": key,
                "correct": sum(max(range(len(p)), key=p.__getitem__) == y for p, y in values),
                "incorrect": sum(max(range(len(p)), key=p.__getitem__) != y for p, y in values),
                **(scores(values) or {}),
            }
            for key, values in sorted(number_by_model.items())
        ]
        research = (
            score_research(self.fixtures.football, [match for _, match in listed], actual, now)
            if listed
            else {}
        )
        fixture_count = self.fixtures.canonical_total(opts, opts.competition)
        return {
            "as_of": now,
            "report_at": last_report,
            "category": opts.category,
            "fixtures": fixture_count,
            "evaluated": len(first),
            "states": dict(states),
            "unavailable": max(0, fixture_count - len(first)),
            "coverage": len(first) / fixture_count if fixture_count else None,
            "breakdown": metrics,
            "totals": totals,
            "timeline": series,
            "research": research,
        }
