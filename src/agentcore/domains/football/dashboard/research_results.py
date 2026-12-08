"""Project immutable match research into explicit distributions and coverage gaps."""

from datetime import datetime
from itertools import accumulate
from math import ceil, exp, fsum, isfinite, sqrt
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from agentcore.contracts import Contract
from agentcore.dashboard.read import object_of
from agentcore.domains.football.daily.advanced import nll
from agentcore.domains.football.daily.count_lifecycle import Candidate, CountForecast
from agentcore.domains.football.daily.math import expected_goals, valid
from agentcore.domains.football.daily.research_output import ResearchStatus
from agentcore.domains.football.daily.service import DailyMatch
from agentcore.domains.football.dashboard.forecast_history import (
    ForecastArtifact,
    History,
    numeric,
    sample_count,
)
from agentcore.domains.football.research.accountability import PRODUCTION_INPUTS
from agentcore.domains.football.research.adaptive_evaluation import HALF_MODELS
from agentcore.domains.football.research.events import REFERENCE, Definition, GoalForecast, Registry
from agentcore.domains.football.research.store import ResearchRow

type Lane = Literal["adaptive", "reference", "joint", "count", "candidate"]


class Result(Contract):
    event: str
    definition: Definition
    lane: Lane
    version: str
    status: ResearchStatus
    probabilities: list[float]
    origin: Literal["stored_distribution", "stored_count_parameters", "stored_threshold"]
    expected: float | None = None
    interval: tuple[int, int] | None = None
    tail_from: int | None = None
    dispersion: float | None = None
    factor_count: int | None = None
    observed_factors: int | None = None
    history: History


class Measurements(Contract):
    outputs: list[Result]
    missing: dict[str, str]


def count_distribution(mean: float, dispersion: float) -> list[float]:
    # Each known count keeps its original mass. The final bin holds the remaining upper tail.
    if not all(isfinite(item) and item >= 0 for item in (mean, dispersion)):
        return []
    if mean == 0:
        return [1.0]
    variance = mean + dispersion * mean * mean
    limit = ceil(min(256.0, max(24.0, mean + 7 * sqrt(variance))))
    exact = [exp(-nll(count, mean, dispersion)) for count in range(limit)]
    probabilities = [*exact, max(0.0, 1 - fsum(exact))]
    return probabilities if valid(probabilities) else []


def count_interval(values: list[float]) -> tuple[int, int]:
    cumulative = list(accumulate(values))

    def quantile(threshold: float) -> int:
        return next((i for i, p in enumerate(cumulative) if p >= threshold), len(values) - 1)

    return quantile(0.05), quantile(0.95)


def count_output(
    event: str,
    model: str,
    status: ResearchStatus,
    mean: float,
    dispersion: float,
    history: History,
    factors: tuple[int | None, int | None],
    *,
    lane: Lane = "count",
) -> Result | None:
    probabilities = count_distribution(mean, dispersion)
    if not probabilities:
        return None
    return Result(
        event=event,
        definition=Definition(family=event, operation="count"),
        lane=lane,
        version=model,
        status=status,
        probabilities=probabilities,
        origin="stored_count_parameters",
        expected=mean,
        interval=count_interval(probabilities),
        tail_from=len(probabilities) - 1 if len(probabilities) > 1 else None,
        dispersion=dispersion,
        factor_count=factors[0],
        observed_factors=factors[1],
        history=history,
    )


class ResultReader:
    def __init__(self, db: Session, match: DailyMatch, cutoff: datetime) -> None:
        self.db, self.match, self.cutoff = db, match, cutoff
        self.review = match.factor_review
        pair = match.comparison
        self.adaptive = pair.challenger if pair else None
        self.reference = pair.reference if pair else None
        self.study = ForecastArtifact.at(db, self.review.dataset if self.review else None, cutoff)
        self.goal_study = self.study
        if self.adaptive and (
            not self.study or self.study.model.dataset != self.adaptive.identity.artifact
        ):
            self.goal_study = ForecastArtifact.at(db, self.adaptive.identity.artifact, cutoff)
        registry = Registry.load()
        self.catalog = registry.goals()
        for family in registry.thresholds:
            self.catalog.update(registry.count(family))
        self.unusable: set[str] = set()

    def goals(
        self,
        probabilities: dict[str, list[float]],
        lane: Lane,
        *,
        forecast: GoalForecast | None = None,
        half: str | None = None,
    ) -> list[Result]:
        study = self.goal_study if forecast else self.study
        definitions = forecast.definitions if forecast else self.catalog
        reference = lane == "reference"
        version = self.review_version(half)
        if forecast:
            version = forecast.identity.name if reference else forecast.identity.version
        elif reference:
            version = self.match.model
        results = []
        for event, values in probabilities.items():
            identifier = f"{half}:{event}" if half else event
            if not valid(values):
                self.unusable.add(identifier)
                continue
            definition = definitions.get(event, Definition(family=event, operation="class"))
            factors = self.goal_factors(definition, study, forecast, reference, half)
            history = (
                study.archive_goals(self.match.competition, event, definition, forecast, half=half)
                if study and (forecast or not reference)
                else History(reason="no_bound_artifact")
            )
            is_count = definition.operation == "count"
            results.append(
                Result(
                    event=identifier,
                    definition=definition,
                    lane=lane,
                    version=version,
                    status=forecast.status
                    if forecast
                    else "reference"
                    if reference
                    else "research",
                    probabilities=values,
                    origin="stored_distribution",
                    expected=expected_goals(values) if is_count else None,
                    interval=count_interval(values) if is_count else None,
                    factor_count=factors[0],
                    observed_factors=factors[1],
                    history=history,
                )
            )
        return results

    def review_version(self, half: str | None) -> str:
        if self.study:
            return self.study.model.version
        if self.review:
            target = HALF_MODELS[half][0] if half in HALF_MODELS else "home_goals"
            saved = self.review.categories.get(target)
            if saved and saved.model:
                return saved.model
        return "version_unlinked"

    def goal_factors(
        self,
        definition: Definition,
        study: ForecastArtifact | None,
        forecast: GoalForecast | None,
        reference: bool,
        half: str | None,
    ) -> tuple[int | None, int | None]:
        if reference:
            if (forecast and forecast.identity == REFERENCE) or (
                not forecast and self.match.model == REFERENCE.name
            ):
                return len(PRODUCTION_INPUTS), None
            return None, None
        if not study or (forecast is not None and study.model.identity() != forecast.identity):
            return None, None
        home, away = HALF_MODELS.get(half or "", ("home_goals", "away_goals"))
        targets = {"home_goals": (home,), "away_goals": (away,)}.get(
            definition.family, (home, away)
        )
        saved = self.review.categories if self.review else {}
        observed = (
            forecast.observed_inputs
            if forecast
            else {key: saved[key].experiment_features for key in targets if key in saved}
        )
        return study.factor_counts({key: observed.get(key, ()) for key in targets})

    def counts(self) -> list[Result]:
        results = []
        if self.review:
            for event, saved in self.review.categories.items():
                if saved.research_mean is None:
                    continue
                model = saved.model or "version_unlinked"
                study = self.study
                fit = study.model.models.get(event) if study else None
                bound = (
                    study
                    if study
                    and fit
                    and study.model.version == model
                    and fit.dispersion == saved.dispersion
                    else None
                )
                factors = (
                    bound.factor_counts({event: saved.experiment_features})
                    if bound
                    else (None, None)
                )
                measure = (
                    bound.archive_counts(event, self.match.competition, None)
                    if bound
                    else History(reason="no_bound_artifact")
                )
                output = count_output(
                    event,
                    model,
                    "research",
                    saved.research_mean,
                    saved.dispersion,
                    measure,
                    factors,
                )
                if output is None:
                    self.unusable.add(event)
                else:
                    results.append(output)
                for raw, p in saved.thresholds_at_least.items():
                    if raw.isdecimal() and 1 <= int(raw) <= 100 and 0 <= p <= 1:
                        minimum = int(raw)
                        definition = Definition(
                            family=event, operation="threshold", minimum=minimum
                        )
                        event_id = next(
                            (key for key, value in self.catalog.items() if value == definition),
                            f"{event}_at_least_{minimum}",
                        )
                        results.append(
                            Result(
                                event=event_id,
                                definition=definition,
                                version=model,
                                status="research",
                                lane="count",
                                probabilities=[1 - p, p],
                                origin="stored_threshold",
                                factor_count=factors[0],
                                observed_factors=factors[1],
                                history=bound.archive_counts(event, self.match.competition, minimum)
                                if bound
                                else measure,
                            )
                        )
        for saved_count in self.match.count_forecasts:
            output = self.candidate(saved_count)
            if output is None:
                self.unusable.add(saved_count.category)
            else:
                results.append(output)
        return results

    def candidate(self, saved: CountForecast) -> Result | None:
        row = self.db.get(ResearchRow, saved.candidate)
        candidate = (
            Candidate.model_validate(row.data)
            if row and row.kind == "count_candidate" and row.created_at <= self.cutoff
            else None
        )
        history = History(reason="no_bound_artifact")
        version = saved.candidate
        factors: tuple[int | None, int | None] = (None, None)
        if (
            candidate
            and candidate.category == saved.category
            and candidate.dispersion == saved.dispersion
        ):
            study = ForecastArtifact.at(self.db, candidate.dataset, self.cutoff)
            if (
                study
                and candidate.fitted is not None
                and study.model.models.get(saved.category) == candidate.fitted
            ):
                version = study.model.version
                observed = (
                    self.review.categories.get(saved.category)
                    if self.review and self.review.dataset == candidate.dataset
                    else None
                )
                groups, measured = study.factor_counts(
                    {saved.category: observed.experiment_features if observed else ()}
                )
                factors = (groups, measured if observed else None)
                history = study.archive_counts(saved.category, self.match.competition, None)
            else:
                history = self.candidate_history(saved.candidate, candidate.league)
        return count_output(
            saved.category,
            version,
            "approved" if saved.active else "shadow",
            saved.mean,
            saved.dispersion,
            history,
            factors,
            lane="candidate",
        )

    def candidate_history(self, key: str, league: str) -> History:
        report = self.db.scalar(
            select(ResearchRow)
            .where(
                ResearchRow.kind == "count_performance",
                ResearchRow.created_at <= self.cutoff,
                ResearchRow.data["candidate"].astext == key,
            )
            .order_by(ResearchRow.created_at.desc())
            .limit(1)
        )
        metrics = object_of(report.data.get("metrics")) if report else {}
        samples = sample_count(metrics.get("count"))
        if samples:
            return History(
                samples=samples,
                scope="pooled" if league == "all" else "competition",
                population="shadow",
                log_loss=numeric(metrics.get("count_log_loss")),
                mae=numeric(metrics.get("count_mae")),
            )
        return History(reason="no_event_measurement")

    def missing(self, event: str) -> str:
        if self.match.abstention:
            return self.match.abstention
        if event in self.unusable:
            return "invalid_saved_distribution"
        if not self.review:
            return "not_in_original_snapshot"
        definition = self.catalog.get(event)
        family = definition.family if definition else event
        if definition and definition.minimum is not None:
            return "threshold_not_recorded"
        if self.study and family not in self.study.model.models:
            return "no_fitted_target"
        return "category_not_recorded"

    def read(self) -> Measurements:
        outputs = []
        if self.adaptive:
            outputs.extend(
                self.goals(self.adaptive.probabilities, "adaptive", forecast=self.adaptive)
            )
        if self.review:
            outputs.extend(self.goals(self.review.joint_goals, "joint"))
            for half, values in self.review.period_probabilities.items():
                outputs.extend(self.goals(values, "joint", half=half))
        values = self.reference.probabilities if self.reference else self.match.probabilities
        outputs.extend(self.goals(values, "reference", forecast=self.reference))
        outputs.extend(self.counts())
        expected = set(self.catalog) | {"player_performance"}
        expected.update(name for targets in HALF_MODELS.values() for name in targets)
        if self.review:
            expected.update(self.review.categories)
        present = {item.event for item in outputs}
        return Measurements(
            outputs=outputs,
            missing={event: self.missing(event) for event in sorted(expected - present)},
        )
