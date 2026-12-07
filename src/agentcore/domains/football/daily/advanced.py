"""Chronological, category-specific count experiments with local reviewed data."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from hashlib import sha256
from math import exp, lgamma, log, log1p
from statistics import mean, pvariance
from time import monotonic
from typing import TYPE_CHECKING, Any

from pydantic import JsonValue
from sqlalchemy import select, text

from agentcore.contracts import AgentContext, Payload
from agentcore.domains.football.daily.count_lifecycle import (
    evaluate_shadows,
    register_candidates,
    vector,
)
from agentcore.domains.football.daily.service import DailyInput, DailyReport
from agentcore.domains.football.pitch_bulk import cached_listings
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.features import replay
from agentcore.domains.football.research.service import Request
from agentcore.domains.football.research.store import ResearchRow, ResearchStore

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

VERSION = "football-advanced-count-v1"
KEYS = {
    "corners": "corners",
    "yellow_cards": "yellow_cards",
    "shots": "total_shots",
    "shots_on_target": "ShotsOnTarget",
}
CATEGORIES = (*KEYS, "first_half_goals", "player_performance")


def labels(data: Any) -> dict[str, int]:
    """Only explicit whole-match native counts, ignoring duplicate agreeing fields."""
    values: dict[str, set[int]] = defaultdict(set)
    if not isinstance(data, dict):
        return {}
    for period in data.get("periods", []):
        if period.get("period") != "All":
            continue
        for group in period.get("groups", []):
            for item in group.get("items", []):
                h, a = str(item.get("home", "")), str(item.get("away", ""))
                if h.isdecimal() and a.isdecimal() and max(int(h), int(a)) <= 100:
                    values[item.get("key", "")].add(int(h) + int(a))
    return {
        category: next(iter(values[key])) for category, key in KEYS.items() if len(values[key]) == 1
    }


@dataclass(frozen=True)
class Example:
    day: date
    league: str
    features: tuple[float, ...]
    target: int


def partition(examples: list[Example]) -> tuple[list[Example], list[Example], list[Example]]:
    days = sorted({row.day for row in examples})
    if len(days) < 10:
        return [], [], []
    a, b = days[len(days) * 6 // 10], days[len(days) * 8 // 10]
    return (
        [row for row in examples if row.day < a],
        [row for row in examples if a <= row.day < b],
        [row for row in examples if row.day >= b],
    )


def nll(y: int, mu: float, dispersion: float = 0) -> float:
    if dispersion <= 1e-8:
        return mu - y * log(mu) + lgamma(y + 1)
    r = 1 / dispersion
    ratio = log1p(mu / r)
    return lgamma(r) + lgamma(y + 1) - lgamma(y + r) + r * ratio + y * (ratio - log(mu / r))


def estimate(features: tuple[float, ...], weights: list[float]) -> float:
    return exp(min(5, max(-5, sum(a * b for a, b in zip(weights, features, strict=True)))))


def fit(rows: list[Example], baseline: float, penalty: float) -> list[float]:
    weights = [log(baseline)] + [0.0] * (len(rows[0].features) - 1)
    for _ in range(65):
        gradients = [0.0] * len(weights)
        for row in rows:
            diff = estimate(row.features, weights) - row.target
            for i, feature in enumerate(row.features):
                gradients[i] += diff * feature
        for i, gradient in enumerate(gradients):
            weights[i] -= 0.015 * (gradient / len(rows) + (penalty * weights[i] if i else 0))
    return weights


def evaluate(rows: list[Example]) -> Payload:
    train, validation, test = partition(rows)
    if min(len(train), len(validation), len(test)) < 20:
        return {
            "available": False,
            "population": len(rows),
            "reason": "insufficient_chronological_labels",
        }
    mu = max(0.01, mean(row.target for row in train))
    dispersion = max(0, (pvariance(row.target for row in train) - mu) / mu**2)
    timings: dict[str, tuple[list[float], float]] = {}
    start = monotonic()
    models = [(p, fit(train, mu, p)) for p in (0.05, 0.2, 1.0)]
    penalty, weights = min(
        models,
        key=lambda item: mean(
            nll(row.target, estimate(row.features, item[1])) for row in validation
        ),
    )
    timings["poisson_mean"] = ([mu] * len(test), 0)
    timings["negative_binomial_mean"] = ([mu] * len(test), dispersion)
    timings["regularized_poisson"] = ([estimate(row.features, weights) for row in test], 0)
    scores: Payload = {}
    for key, (predicted, shape) in timings.items():
        scores[key] = {
            "log_loss": mean(
                nll(row.target, v, shape) for row, v in zip(test, predicted, strict=True)
            ),
            "mae": mean(abs(row.target - v) for row, v in zip(test, predicted, strict=True)),
        }
    return {
        "available": True,
        "population": len(rows),
        "train": len(train),
        "validation": len(validation),
        "test": len(test),
        "test_from": min(row.day for row in test).isoformat(),
        "test_to": max(row.day for row in test).isoformat(),
        "test_leagues": list[JsonValue](sorted({row.league for row in test})),
        "variance_mean": pvariance(row.target for row in train) / mu,
        "dispersion": dispersion,
        "l2": penalty,
        "elapsed_ms": round((monotonic() - start) * 1000),
        "models": scores,
        "production": "research_only",
    }


def sample(football: "FootballService") -> dict[str, list[Example]]:
    links = {}
    for listing in cached_listings(football).values():
        mapping = listing["mapping"]
        if isinstance(mapping, dict):
            links.update(
                {
                    key: str(value["canonical"])
                    for key, value in mapping.items()
                    if isinstance(value, dict) and value.get("status") == "matched"
                }
            )
    with football.repository.sessions() as db:
        stats = {
            links[mid]: labels(raw)
            for mid, raw in db.execute(
                select(ResearchRow.data["match"].astext, ResearchRow.data["data"])
                .where(
                    ResearchRow.kind == "pitch_detail",
                    ResearchRow.data["field"].astext == "stats",
                    ResearchRow.data["status"].astext == "observed",
                )
                .order_by(ResearchRow.created_at, ResearchRow.key)
            )
            if mid in links
        }
    result: dict[str, list[Example]] = {key: [] for key in CATEGORIES}
    for league, fixtures in football.research.rows(Request()).items():
        if league.startswith("uefa_"):
            continue  # Source "All" semantics can include extra time.
        items = {identity(row): row for row in fixtures}
        for row in replay(fixtures):
            f = row.feature
            if min(f.home_games, f.away_games) < 2:
                continue
            item = items[f.fixture]
            total = dict(stats.get(f.fixture, {}))
            if item.result and item.result.half_time is not None:
                total["first_half_goals"] = sum(item.result.half_time)
            for key, value in total.items():
                result[key].append(Example(item.source_date, league, vector(f), value))
    return result


def summarize(values: Iterable[tuple[str, Any]]) -> list[str]:
    output = []
    for key, value in values:
        if not value["available"]:
            output.append(f"{key} · etiket {value['population']} · model kapalı")
            continue
        scores = value["models"]
        best = min(scores, key=lambda name: scores[name]["log_loss"])
        output.append(
            f"{key} · test {value['test']} · varyans/ortalama {value['variance_mean']:.2f} · "
            f"en düşük log kayıp {best} {scores[best]['log_loss']:.3f}"
        )
    return output


async def advanced(
    football: "FootballService",
    context: AgentContext,
    request: DailyInput,
) -> DailyReport:
    context.require("football:experiment")
    rows = sample(football)
    signature = sha256(repr(rows).encode()).hexdigest()
    key = f"advanced-count:{VERSION}:{signature}"
    with football.repository.sessions.begin() as db:
        db.execute(text("SELECT pg_advisory_xact_lock(913790442)"))
        if existing := db.get(ResearchRow, key):
            register_candidates(db, rows, signature, datetime.now(UTC))
            ready = evaluate_shadows(football, db, datetime.now(UTC))
            return DailyReport.model_validate(existing.data["report"]).model_copy(
                update={"promotion_ready": ready}
            )
        results = {key: evaluate(value) for key, value in rows.items()}
        report = DailyReport(
            title="Bağımsız futbol sayım deneyleri",
            lines=[
                "Geriye dönük deney · üretim modelleri korunuyor.",
                *summarize(results.items()),
            ],
        )
        ResearchStore.put(
            db,
            key,
            "advanced_count_evaluation",
            {
                "dataset": signature,
                "version": VERSION,
                "hypothesis": "dispersion_or_pregame_form_improves_count_likelihood",
                "results": {k: v for k, v in results.items()},
                "report": report.model_dump(mode="json"),
            },
            datetime.now(UTC),
        )
        now = datetime.now(UTC)
        register_candidates(db, rows, signature, now)
        return report.model_copy(update={"promotion_ready": evaluate_shadows(football, db, now)})
