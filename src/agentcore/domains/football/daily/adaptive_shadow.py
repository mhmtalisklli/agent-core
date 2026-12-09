"""Record the evaluated rolling candidate alongside the unchanged preferred forecast."""

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import select
from sqlalchemy.orm import Session

from agentcore.contracts import Contract
from agentcore.domains.football.research.accountability import assess, compare_fixture
from agentcore.domains.football.research.adaptive_study import PROTOCOL_REVISION
from agentcore.domains.football.research.challenger import ResearchModels
from agentcore.domains.football.research.events import GoalForecast
from agentcore.domains.football.research.factor_registry import add_discovered
from agentcore.domains.football.research.store import ResearchRow

if TYPE_CHECKING:
    from agentcore.domains.football.daily.service import DailyMatch


class ShadowCount(Contract):
    mean: float
    dispersion: float
    thresholds: dict[str, float]


class AdaptiveShadow(Contract):
    goals: GoalForecast
    periods: dict[str, dict[str, list[float]]]
    counts: dict[str, ShadowCount]


def candidate_at(
    db: Session, cutoff: datetime, incumbent: ResearchModels | None
) -> ResearchModels | None:
    if not incumbent:
        return None
    row = db.scalar(
        select(ResearchRow)
        .where(
            ResearchRow.kind == "factor_challenger",
            ResearchRow.created_at <= cutoff,
            ResearchRow.data["metrics"]["protocol_revision"].astext == str(PROTOCOL_REVISION),
            ResearchRow.data["metrics"]["choice"].astext == "candidate_only",
        )
        .order_by(ResearchRow.created_at.desc(), ResearchRow.key.desc())
        .limit(1)
    )
    if not row:
        return None
    bundle = ResearchModels.model_validate(row.data["models"])
    if bundle.dataset == incumbent.dataset or not bundle.registry:
        return None
    return bundle


def make_shadow(match: "DailyMatch", bundle: ResearchModels | None) -> AdaptiveShadow | None:
    if not match.probabilities or not match.factor_review or bundle is None or not bundle.registry:
        return None
    vector = add_discovered(
        match.factor_review.vector, bundle.discovered_factors, match.competition
    )
    if any(measure.available_at > vector.cutoff for measure in vector.measures.values()):
        return None
    review = assess(match.snapshot, vector, match.factors, True, bundle, match.kickoff)
    comparison = compare_fixture(
        match.snapshot, review, bundle.registry, bundle, shadow=True, approved=False
    )
    if comparison.challenger is None:
        return None
    return AdaptiveShadow(
        goals=comparison.challenger,
        periods=review.period_probabilities,
        counts={
            name: ShadowCount(
                mean=value.research_mean,
                dispersion=value.dispersion,
                thresholds=value.thresholds_at_least,
            )
            for name, value in review.categories.items()
            if value.research_mean is not None
        },
    )
