"""Provide prospective error diagnostics to the existing adaptive research lifecycle."""

from collections import defaultdict
from datetime import datetime, timedelta
from hashlib import sha256
from json import dumps
from math import sqrt
from statistics import mean

from pydantic import JsonValue
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentcore.contracts import Payload
from agentcore.domains.football.daily.evaluation import Settlement, current_evaluations
from agentcore.domains.football.daily.evaluation_metrics import Sample, independent, metrics
from agentcore.domains.football.daily.forecast_reports import ISTANBUL
from agentcore.domains.football.research.store import ResearchRow, ResearchStore

KIND = "forecast_feedback"
MIN_FIXTURES = 20
MIN_MATCHDAYS = 3


def signals(entries: list[Sample], score: Payload) -> list[str]:
    by_day: dict[str, list[float]] = defaultdict(list)
    fixture_days = set()
    observed = []
    for item in entries:
        when = item.snapshot.kickoff or item.snapshot.forecast_at
        day = when.astimezone(ISTANBUL).date().isoformat()
        fixture_days.add(day)
        value = item.evaluation
        if value.observed is not None:
            observed.append(value.observed)
            if value.error is not None:
                by_day[day].append(value.error)
            elif value.event_probability is not None:
                by_day[day].append(value.event_probability - value.observed)
            elif value.predicted_probability is not None and value.correct is not None:
                by_day[day].append(value.predicted_probability - value.correct)
    if len(entries) < MIN_FIXTURES or len(fixture_days) < MIN_MATCHDAYS:
        return []
    average_gap = mean(error for errors in by_day.values() for error in errors) if by_day else 0
    operation = entries[0].evaluation.operation
    minimum_gap = max(0.15, mean(observed) * 0.10) if operation == "count" and observed else 0.10
    same_direction = sum(mean(errors) * average_gap > 0 for errors in by_day.values())
    problems = []
    if abs(average_gap) > minimum_gap and same_direction >= max(3, 0.75 * len(by_day)):
        problems.append(
            {"count": "count_bias", "threshold": "threshold_calibration"}.get(
                operation, "class_calibration"
            )
        )
    coverage, mass = score["interval_coverage"], score["interval_mass"]
    if isinstance(coverage, float) and isinstance(mass, float):
        if coverage + 1.96 * sqrt(mass * (1 - mass) / len(entries)) < mass - 0.05:
            problems.append("interval_undercoverage")
    return problems


def latest_feedback(db: Session, cutoff: datetime) -> ResearchRow | None:
    return db.scalar(
        select(ResearchRow)
        .where(ResearchRow.kind == KIND, ResearchRow.created_at <= cutoff)
        .order_by(ResearchRow.created_at.desc(), ResearchRow.key.desc())
        .limit(1)
    )


def record_feedback(db: Session, now: datetime) -> None:
    groups: dict[tuple[str, str, str | None], list[Sample]] = defaultdict(list)
    items: list[Sample] = []
    for row in current_evaluations(db, start=now - timedelta(days=30), end=now, as_of=now):
        snapshot = Settlement.model_validate(row.data)
        items.extend(
            Sample(snapshot, value) for value in snapshot.evaluations if value.state == "settled"
        )
    for entry in independent(items):
        for competition in (None, entry.snapshot.competition):
            groups[entry.model, entry.evaluation.event, competition].append(entry)
    if not groups:
        return
    summaries: list[JsonValue] = []
    for (model, target, competition), entries in sorted(
        groups.items(), key=lambda item: (item[0][0], item[0][1], item[0][2] or "")
    ):
        value = entries[0].evaluation
        score = metrics(entries)
        summaries.append(
            {
                "model": model,
                "version": value.version,
                "lane": value.lane,
                "competition": competition,
                "event": target,
                "family": value.family,
                "metrics": score,
                "signals": list[JsonValue](signals(entries, score)),
            }
        )
    fingerprint = sha256(dumps(summaries, sort_keys=True).encode()).hexdigest()
    if (prior := latest_feedback(db, now)) and prior.data.get("fingerprint") == fingerprint:
        return
    parents = prior.key if prior else ""
    revision = sha256(f"{parents}:{fingerprint}".encode()).hexdigest()
    ResearchStore.put(
        db,
        f"forecast-feedback:{revision}",
        KIND,
        {"fingerprint": fingerprint, "window_days": 30, "groups": summaries},
        now,
    )
