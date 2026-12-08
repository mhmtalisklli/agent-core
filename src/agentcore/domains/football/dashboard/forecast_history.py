"""Resolve historical measurements for the artifact that produced a saved forecast."""

from datetime import datetime
from math import isfinite
from typing import Any, Literal

from sqlalchemy.orm import Session

from agentcore.contracts import Contract
from agentcore.dashboard.read import object_of
from agentcore.domains.football.research.challenger import ResearchModels
from agentcore.domains.football.research.events import Definition, GoalForecast
from agentcore.domains.football.research.factor_registry import factor_columns
from agentcore.domains.football.research.store import ResearchRow

type Scope = Literal["competition", "pooled"]


class History(Contract):
    samples: int | None = None
    scope: Scope | None = None
    population: Literal["held_out", "independent", "shadow"] | None = None
    reason: Literal["no_bound_artifact", "no_event_measurement", "empty_holdout"] | None = None
    log_loss: float | None = None
    mae: float | None = None
    brier: float | None = None
    calibration_error: float | None = None
    accuracy: float | None = None
    selection_samples: int | None = None
    calibration_samples: int | None = None


def numeric(value: object) -> float | None:
    return (
        float(value)
        if isinstance(value, int | float) and not isinstance(value, bool) and isfinite(value)
        else None
    )


def sample_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def scorecard(
    value: object,
    scope: Scope,
    population: Literal["held_out", "independent"] = "held_out",
) -> History | None:
    values = object_of(value)
    n = sample_count(values.get("n", values.get("count")))
    if not n:
        return None
    return History(
        samples=n,
        scope=scope,
        population=population,
        log_loss=numeric(values.get("log_loss")),
        mae=numeric(values.get("mae")),
        brier=numeric(values.get("brier")),
        calibration_error=numeric(values.get("ece")),
        accuracy=numeric(values.get("accuracy")),
    )


class ForecastArtifact:
    def __init__(self, row: ResearchRow) -> None:
        self.model = ResearchModels.model_validate(row.data["models"])
        self.metrics = object_of(row.data.get("metrics"))
        self.provenance = object_of(self.metrics.get("event_provenance"))

    @classmethod
    def at(cls, db: Session, dataset: str | None, cutoff: datetime) -> "ForecastArtifact | None":
        if not dataset:
            return None
        row = db.get(ResearchRow, f"factor-challenger:{dataset}")
        if row is None or row.kind != "factor_challenger" or row.created_at > cutoff:
            return None
        artifact = cls(row)
        return (
            artifact
            if artifact.model.dataset == dataset and artifact.model.trained_at <= cutoff
            else None
        )

    def factor_counts(self, inputs: dict[str, tuple[str, ...]]) -> tuple[int | None, int | None]:
        all_groups: set[str] = set()
        observed: set[str] = set()
        for target, features in inputs.items():
            model = self.model.models.get(target)
            if not model:
                return None, None
            columns = factor_columns(model.complete_features, self.model.discovered_factors)
            trained = {name.split(".", 1)[-1] for name in model.names}
            measured = {name.split(".", 1)[-1] for name in set(features).intersection(model.names)}
            all_groups.update(name for name, keys in columns.items() if trained.intersection(keys))
            observed.update(name for name, keys in columns.items() if measured.intersection(keys))
        return len(all_groups), len(observed)

    def archive_counts(self, target: str, competition: str, minimum: int | None) -> History:
        entry = object_of(object_of(self.metrics.get("counts")).get(target))
        local = object_of(object_of(entry.get("by_league")).get(competition))
        global_scores = object_of(entry.get("scores"))
        legacy_role = str(entry.get("selected_on_validation", ""))
        local_scores = object_of(local.get("multi_factor") or local.get("candidate"))
        pooled_scores = object_of(
            global_scores.get("multi_factor")
            or object_of(entry.get("test_metrics")).get(legacy_role)
        )
        if minimum is None:
            report = scorecard(local_scores, "competition") or scorecard(pooled_scores, "pooled")
        else:
            level = str(minimum)
            report = scorecard(object_of(local_scores.get("thresholds")).get(level), "competition")
            report = report or scorecard(
                object_of(pooled_scores.get("thresholds")).get(level), "pooled"
            )
            if report is None:
                legacy = object_of(object_of(entry.get("thresholds")).get(level))
                report = scorecard(legacy.get(legacy_role), "pooled")
        return report or self.empty(entry)

    def archive_goals(
        self,
        competition: str,
        event: str,
        definition: Definition,
        forecast: GoalForecast | None,
        *,
        half: str | None = None,
    ) -> History:
        role = "reference" if forecast and forecast.status == "reference" else "multi_factor"
        if half:
            events = object_of(object_of(self.metrics.get("half_outcomes")).get(half))
        else:
            identity = forecast.identity if forecast else self.model.identity()
            if (
                object_of(self.provenance.get(role)) != identity.model_dump(mode="json")
                or object_of(self.provenance.get("definitions")).get(event)
                != definition.model_dump(mode="json")
                or (
                    forecast is not None
                    and (
                        self.provenance.get("registry") != forecast.registry
                        or object_of(self.provenance.get("calibration")).get(role)
                        != forecast.calibration
                        or (
                            role == "multi_factor"
                            and (
                                self.model.data_cutoff != forecast.training_cutoff
                                or forecast.artifact_record
                                != f"factor-challenger:{self.model.dataset}"
                            )
                        )
                    )
                )
            ):
                return History(reason="no_bound_artifact")
            independent = object_of(self.metrics.get("independent_goals"))
            report = self._event(independent, competition, event, role, "independent")
            if report:
                return report
            events = object_of(self.metrics.get("joint_goals"))
        return self._event(events, competition, event, role, "held_out") or self.empty()

    @staticmethod
    def _event(
        data: dict[str, Any],
        competition: str,
        event: str,
        role: str,
        population: Literal["held_out", "independent"],
    ) -> History | None:
        return scorecard(
            object_of(data.get(f"{competition}:{event}")).get(role), "competition", population
        ) or scorecard(object_of(data.get(event)).get(role), "pooled", population)

    def empty(self, target: dict[str, Any] | None = None) -> History:
        counts = object_of(self.provenance.get("population"))
        n = (
            sample_count(target.get("test"))
            if target is not None
            else sample_count(object_of(counts.get("held_out")).get("n"))
        )
        return History(
            samples=0 if n == 0 else None,
            reason="empty_holdout" if n == 0 else "no_event_measurement",
            selection_samples=sample_count(target.get("selection"))
            if target is not None
            else sample_count(object_of(counts.get("selection")).get("n")),
            calibration_samples=sample_count(target.get("calibration"))
            if target is not None
            else sample_count(object_of(counts.get("calibration")).get("n")),
        )
