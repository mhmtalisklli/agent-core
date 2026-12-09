"""Read the latest eligible joint forecast without exposing trial-source evidence."""

from collections.abc import Mapping
from datetime import datetime

from pydantic import AwareDatetime
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentcore.contracts import Contract
from agentcore.dashboard.read import object_of
from agentcore.domains.football.daily.math import valid
from agentcore.domains.football.dashboard.forecast_history import History, numeric, sample_count
from agentcore.domains.football.dashboard.research_results import Measurements, Result
from agentcore.domains.football.research.events import Definition
from agentcore.domains.football.research.forecast_values import count_interval
from agentcore.domains.football.research.unified_lifecycle import PROSPECT
from agentcore.domains.football.research.unified_model import PRIMITIVES, SPLITS, SUMS
from agentcore.domains.football.research.unified_study import ARTIFACT
from agentcore.domains.football.statpal_store import StatPalObservationRow

CLASSES = {"result": 3, "both_score": 2}
TARGETS = (
    set(PRIMITIVES)
    | SUMS.keys()
    | SPLITS.keys()
    | CLASSES.keys()
    | {
        "second_half_home_goals",
        "second_half_away_goals",
    }
)


def expectation(values: list[float]) -> float | None:
    return sum(index * value for index, value in enumerate(values)) if values else None


class Snapshot(Contract):
    created_at: AwareDatetime
    cutoff: AwareDatetime
    version: str
    competition: str
    artifact: str
    distributions: dict[str, list[float]]

    def preview(self) -> dict[str, object]:
        values = self.distributions
        return {
            "researched_at": self.created_at,
            "probabilities": values.get("result"),
            "both_score": values["both_score"][1] if "both_score" in values else None,
            "expected_home_goals": expectation(values.get("home_goals", [])),
            "expected_away_goals": expectation(values.get("away_goals", [])),
            "count_preview": {
                name: expectation(values[name])
                for name in ("corners", "yellow_cards", "red_cards", "shots", "shots_on_target")
                if name in values
            },
        }

    def measurements(self, db: Session, now: datetime) -> Measurements:
        row = StatPalObservationRow
        metrics = db.scalar(
            select(row.payload["report"]["metrics"]).where(
                row.key == self.artifact, row.scope == ARTIFACT, row.retain_until > now
            )
        )
        historical = {}
        for metric in metrics if isinstance(metrics, list) else ():
            value = object_of(metric)
            event = value.get("target")
            scope = value.get("competition")
            if (
                value.get("arm") == "joint_statpal"
                and isinstance(event, str)
                and scope in ("all", self.competition)
                and (n := sample_count(value.get("samples")))
            ):
                historical[event, scope] = History(
                    samples=n,
                    scope="pooled" if scope == "all" else "competition",
                    population="held_out",
                    log_loss=numeric(value.get("log_loss")),
                    brier=numeric(value.get("brier")),
                    mae=numeric(value.get("mae")),
                    calibration_error=numeric(value.get("ece")),
                )
        return Measurements(
            outputs=[
                Result(
                    event=name,
                    definition=Definition(
                        family=name, operation="class" if name in CLASSES else "count"
                    ),
                    lane="joint",
                    version=self.version,
                    status="shadow",
                    probabilities=values,
                    origin="stored_distribution",
                    expected=expectation(values) if name not in CLASSES else None,
                    interval=count_interval(values) if name not in CLASSES else None,
                    history=historical.get((name, self.competition))
                    or historical.get((name, "all"))
                    or History(reason="no_event_measurement"),
                )
                for name, values in self.distributions.items()
            ],
            missing={
                name: "category_not_recorded"
                for name in sorted(TARGETS - self.distributions.keys())
            },
        )


def latest(
    db: Session, kickoffs: Mapping[str, datetime | None], now: datetime
) -> dict[str, Snapshot]:
    if not kickoffs:
        return {}
    row = StatPalObservationRow
    fixture = row.payload["fixture"].astext
    values = db.execute(
        select(
            fixture,
            row.retrieved_at,
            row.payload["kickoff"].astext,
            row.payload["cutoff"].astext,
            row.payload["forecast"].astext,
            row.competition,
            row.work,
            row.payload["probabilities"]["joint_statpal"],
        )
        .where(
            row.scope == PROSPECT,
            row.retrieved_at <= now,
            row.retain_until > now,
            fixture.in_(kickoffs),
        )
        .order_by(row.retrieved_at.desc(), row.key)
    )
    snapshots = {}
    for key, created, start, stamp, version, competition, artifact, outputs in values:
        if key in snapshots or not (start and stamp and version and competition):
            continue
        try:
            kickoff, cutoff = datetime.fromisoformat(start), datetime.fromisoformat(stamp)
        except ValueError:
            continue
        if not (
            cutoff.tzinfo is not None and kickoff == kickoffs[key] and cutoff <= created < kickoff
        ):
            continue
        distributions = {
            name: [float(value) for value in probs]
            for name, probs in object_of(outputs).items()
            if name in TARGETS
            and isinstance(probs, list)
            and all(type(value) in (float, int) for value in probs)
            and valid(probs)
            and (name not in CLASSES or len(probs) == CLASSES[name])
        }
        if distributions:
            snapshots[key] = Snapshot(
                created_at=created,
                cutoff=cutoff,
                version=version,
                competition=competition,
                artifact=artifact,
                distributions=distributions,
            )
    return snapshots
