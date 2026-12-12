"""Chronological, category-specific count experiments with local reviewed data."""

from asyncio import to_thread
from collections import Counter, defaultdict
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
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.count_lifecycle import (
    evaluate_shadows,
    register_candidates,
    register_multifactor,
    threshold_probability,
    vector,
)
from agentcore.domains.football.daily.math import score
from agentcore.domains.football.daily.reasoning import Case, Fact, study_batch
from agentcore.domains.football.daily.service import DailyInput, DailyReport
from agentcore.domains.football.pitch_bulk import match_evidence_many
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.features import replay
from agentcore.domains.football.research.service import Request
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.domains.football.research.validation import paired_week_interval
from agentcore.persistence.models import RunRow

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

VERSION = "football-advanced-count-v3"
KEYS = {
    "corners": "corners",
    "yellow_cards": "yellow_cards",
    "red_cards": "red_cards",
    "fouls": "fouls",
    "shots": "total_shots",
    "shots_on_target": "ShotsOnTarget",
}
CATEGORIES = (
    *KEYS,
    "home_corners",
    "away_corners",
    "home_shots",
    "away_shots",
    "home_shots_on_target",
    "away_shots_on_target",
    "first_half_goals",
    "second_half_goals",
    "player_performance",
)


def integer_stats(data: Any, *, scope: str = "All") -> dict[str, tuple[int, int]]:
    """Keep the actual sides and exclude ambiguous totals, even when sums agree."""
    values: dict[str, set[tuple[int, int]]] = defaultdict(set)
    if not isinstance(data, dict):
        return {}
    for period in data.get("periods", []):
        if period.get("period") != scope:
            continue
        for group in period.get("groups", []):
            for item in group.get("items", []):
                h, a = str(item.get("home", "")), str(item.get("away", ""))
                if h.isdecimal() and a.isdecimal() and max(int(h), int(a)) <= 100:
                    values[item.get("key", "")].add((int(h), int(a)))
    return {key: next(iter(pairs)) for key, pairs in values.items() if key and len(pairs) == 1}


def regulation_statistics(
    data: Any, fixture: Fixture
) -> tuple[dict[str, tuple[int, int]], set[str], str]:
    """Use the two regulation halves or a verified regulation-only match total."""
    first = integer_stats(data, scope="FirstHalf")
    second = integer_stats(data, scope="SecondHalf")
    halves = {
        name: (first[name][0] + second[name][0], first[name][1] + second[name][1])
        for name in first.keys() & second.keys()
    }
    stage = fixture.stage or ""
    league_match = (
        not fixture.competition.startswith("uefa_")
        or stage == "LEAGUE_STAGE"
        or stage.startswith("League,")
    )
    scoreline = fixture.result
    if not league_match or (
        scoreline and (scoreline.extra_time is not None or scoreline.penalties is not None)
    ):
        return halves, set(), "regulation_statistics_unavailable"
    whole = integer_stats(data)
    conflicting = {name for name in whole.keys() & halves.keys() if whole[name] != halves[name]}
    return (
        {name: pair for name, pair in (whole | halves).items() if name not in conflicting},
        conflicting,
        "statistic_missing",
    )


def labels(data: Any, *, competition: str = "", fixture: Fixture | None = None) -> dict[str, int]:
    if fixture is not None:
        values, _, _ = regulation_statistics(data, fixture)
    elif competition.startswith("uefa_"):
        # A competition code alone does not establish regulation time.
        return {}
    else:
        values = integer_stats(data)
    return count_labels(values)


def count_labels(values: dict[str, tuple[int, int]]) -> dict[str, int]:
    result = {category: sum(values[key]) for category, key in KEYS.items() if key in values}
    for family in ("corners", "shots", "shots_on_target"):
        if KEYS[family] in values:
            result[f"home_{family}"], result[f"away_{family}"] = values[KEYS[family]]
    return result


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


def tail_probability(mu: float, shape: float, threshold: int) -> float:
    if shape <= 1e-8:
        return threshold_probability(mu, threshold)
    size = 1 / shape
    initial = point = exp(-size * log1p(mu / size))
    for count in range(1, threshold):
        point *= (size + count - 1) * (mu / (mu + size)) / count
        initial += point
    return min(1.0, max(0.0, 1 - initial))


def evaluate(rows: list[Example]) -> Payload:
    train, validation, test = partition(rows)
    if min(len(train), len(validation), len(test)) < 20:
        return {
            "available": False,
            "population": len(rows),
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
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
    threshold = max(1, round(mu))
    baseline = [nll(row.target, mu) for row in test]
    for key, (predicted, shape) in timings.items():
        distributions = [tail_probability(v, shape, threshold) for v in predicted]
        flags = [
            ([1.0 - p, p], int(row.target >= threshold))
            for p, row in zip(distributions, test, strict=True)
        ]
        losses = [nll(row.target, v, shape) for row, v in zip(test, predicted, strict=True)]
        interval = paired_week_interval(
            [
                (row.day, value - base)
                for row, value, base in zip(test, losses, baseline, strict=True)
            ]
        )
        scores[key] = {
            "log_loss": mean(losses),
            "mae": mean(abs(row.target - v) for row, v in zip(test, predicted, strict=True)),
            "mean_bias": mean(v - row.target for row, v in zip(test, predicted, strict=True)),
            "threshold_scores": score(flags).model_dump(mode="json"),
            "paired_week_interval": list(interval) if interval is not None else None,
        }
    # The smoothed reference can express underdispersion and excess zeros.
    frequencies = Counter(row.target for row in train)
    pseudo = 10
    size = len(train) + pseudo
    empirical_tail = (
        sum(n for target, n in frequencies.items() if target >= threshold)
        + pseudo * threshold_probability(mu, threshold)
    ) / size
    empirical_losses = [
        -log(max(1e-12, (frequencies[row.target] + pseudo * exp(-nll(row.target, mu))) / size))
        for row in test
    ]
    interval = paired_week_interval(
        [
            (row.day, value - base)
            for row, value, base in zip(test, empirical_losses, baseline, strict=True)
        ]
    )
    scores["empirical_smoothed"] = {
        "log_loss": mean(empirical_losses),
        "mae": mean(abs(row.target - mu) for row in test),
        "mean_bias": mean(mu - row.target for row in test),
        "threshold_scores": score(
            [([1.0 - empirical_tail, empirical_tail], int(row.target >= threshold)) for row in test]
        ).model_dump(mode="json"),
        "paired_week_interval": list(interval) if interval is not None else None,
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
        "threshold": threshold,
        "train_zero_frequency": mean(row.target == 0 for row in train),
        "poisson_zero_probability_train": exp(-mu),
        "elapsed_ms": round((monotonic() - start) * 1000),
        "models": scores,
        "production": "research_only",
    }


def sample(
    football: "FootballService",
    *,
    as_of: datetime | None = None,
    groups: dict[str, list[Fixture]] | None = None,
) -> dict[str, list[Example]]:
    cutoff = as_of or datetime.now(UTC)
    source = football.research.rows(Request(), cutoff) if groups is None else groups
    stats = match_evidence_many(
        football,
        {identity(row) for rows in source.values() for row in rows if row.status == "finished"},
        cutoff,
        fields=("stats",),
        observed_post_match=True,
    )
    result: dict[str, list[Example]] = {key: [] for key in CATEGORIES}
    for league, fixtures in source.items():
        items = {identity(row): row for row in fixtures}
        for row in replay(fixtures):
            f = row.feature
            if min(f.home_games, f.away_games) < 2:
                continue
            item = items[f.fixture]
            evidence = stats.get(f.fixture, {}).get("stats", {})
            total = labels(evidence.get("data"), fixture=item)
            half = item.result.half_time if item.result else None
            if half is not None and all(0 <= h <= g for h, g in zip(half, row.goals, strict=True)):
                total["first_half_goals"] = sum(half)
                total["second_half_goals"] = sum(row.goals) - sum(half)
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
    from agentcore.domains.football.daily.outcomes import ingest_recent_outcomes, record_settlements
    from agentcore.domains.football.daily.research_queue import (
        drain,
        enqueue,
        enqueue_discovery,
        enqueue_errors,
        enqueue_feedback,
    )
    from agentcore.domains.football.research.adaptive_study import adaptive_study, artifact
    from agentcore.domains.football.research.challenger import EVENT_MODEL_VERSION, study
    from agentcore.domains.football.research.context_runtime import cycle as contextual_cycle
    from agentcore.domains.football.research.error_study import open_tasks, process_errors
    from agentcore.domains.football.research.factor_discovery import discover
    from agentcore.domains.football.research.factor_engine import archive_examples
    from agentcore.domains.football.research.result_calibration import cycle as calibrate_results
    from agentcore.domains.football.research.unified_lifecycle import cycle as unified_cycle

    if request.research_only:
        from agentcore.platform.models import OccurrenceRow

        with football.repository.sessions() as db:
            owner = db.scalar(select(RunRow.owner_id).where(RunRow.id == context.run_id))
            scheduled = db.scalar(
                select(OccurrenceRow.id)
                .where(
                    OccurrenceRow.run_id == context.run_id,
                    OccurrenceRow.schedule_id == "football_research_backlog",
                )
                .limit(1)
            )
        result = (
            await drain(
                football.research,
                owner,
                context.correlation_id,
                reviewer=football.research.standing_review if scheduled else None,
            )
            if owner
            else {}
        )
        return DailyReport(
            title="Futbol araştırma sırası",
            lines=[f"Tamamlanan inceleme {result.get('completed', 0)}."],
        )
    cutoff = datetime.now(UTC)
    if request.adaptive_only:

        def update() -> tuple[Payload, Payload, dict[str, int], Payload]:
            ingest_recent_outcomes(football, cutoff)
            record_settlements(football, datetime.now(UTC))
            current = datetime.now(UTC)
            calibration = calibrate_results(football, current)
            groups = football.research.rows(Request(), current)
            contextual = contextual_cycle(football, groups, current, context.run_id)
            archive = list(archive_examples(football, groups, current, adaptive=True))
            investigations = process_errors(football, groups, current, archive=archive)
            model = adaptive_study(football, groups, current, archive=archive)
            discoveries = (
                discover(football, groups, datetime.now(UTC), archive=archive) if model else {}
            )
            if discoveries.get("registered"):
                model = adaptive_study(football, groups, datetime.now(UTC), archive=archive)
            unified = unified_cycle(football, groups, current, archive=archive)
            return (
                model,
                discoveries,
                investigations,
                unified
                | {
                    "result_calibration": calibration.get("state", "pending"),
                    "contextual": contextual,
                },
            )

        model, discoveries, investigations, unified = await to_thread(update)
        if model:
            with football.repository.sessions.begin() as db:
                now = datetime.now(UTC)
                enqueue_errors(db, now)
                enqueue(db, model, now)
                enqueue_discovery(db, discoveries, now)
                enqueue_feedback(db, now)
        return DailyReport(
            title="Tam faktörlü araştırma hazırlığı",
            coverage=investigations,
            lines=[
                "Araştırma sürümü ve veri yeterliliği denetlendi."
                if model
                else "Kronolojik eğitim için doğrulanmış örnekler yetersiz.",
                f"Birleşik deneysel öğrenme · {unified.get('state', 'pending')}.",
                "Fikstür bağlamı ve otomatik model terfi koşulları denetlendi.",
                (
                    "Maç sonucu kalibrasyon adayı gölge ölçümde."
                    if unified.get("result_calibration") == "shadow"
                    else "Maç sonucu kalibrasyonu için gözlem bekleniyor."
                ),
            ],
        )
    fixtures = football.research.rows(Request(), cutoff)
    with football.repository.sessions() as db:
        has_errors = bool(open_tasks(db, cutoff))
        prior = artifact(db, cutoff, EVENT_MODEL_VERSION)
        baseline = prior.data if prior else None
    if has_errors:
        await to_thread(process_errors, football, fixtures, cutoff)
    multifactor = (
        baseline if baseline is not None else await to_thread(study, football, fixtures, cutoff)
    )
    rows = sample(football)
    signature = sha256(repr(rows).encode()).hexdigest()
    key = f"advanced-count:{VERSION}:{signature}"
    with football.repository.sessions.begin() as db:
        db.execute(text("SELECT pg_advisory_xact_lock(913790442)"))
        register_multifactor(db, multifactor, datetime.now(UTC))
        enqueue(db, multifactor, datetime.now(UTC))
        if existing := db.get(ResearchRow, key):
            report = DailyReport.model_validate(existing.data["report"])
        else:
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
        ready = evaluate_shadows(football, db, now)
        owner = db.scalar(select(RunRow.owner_id).where(RunRow.id == context.run_id))
        admission = db.get(ResearchRow, f"count-admission-v3:{signature}")
        scoped = admission.data.get("assessments") if admission else None
    if football.research.router and owner and isinstance(scoped, dict):
        cases = []
        for index, (group, targets, challenge) in enumerate(
            (
                ("corners", ("corners",), "team-specific dispersion and rest/form interactions"),
                (
                    "discipline",
                    ("yellow_cards", "red_cards"),
                    "rare positives and competition incentives",
                ),
                (
                    "tempo",
                    ("first_half_goals", "shots", "shots_on_target"),
                    "tempo shifts and sample selection across competitions",
                ),
            ),
            1,
        ):
            statuses = sorted(
                {
                    str(value.get("decision"))
                    for name, value in scoped.items()
                    if name.split(":")[-1] in targets and isinstance(value, dict)
                }
            )
            # Share only our validation outcomes and methodology. Dataset counts,
            # private match records and numerical provider-derived metrics stay local.
            cases.append(
                Case(
                    index,
                    group,
                    (
                        Fact(
                            {
                                "categories": list[JsonValue](targets),
                                "application_gates": list[JsonValue](statuses),
                                "validation": "chronological league comparison and calibration",
                                "question": challenge,
                            }
                        ),
                    ),
                )
            )
        await study_batch(
            football.research,
            owner,
            context.correlation_id,
            f"count-ai-v2:{signature}",
            datetime.now(UTC),
            cases,
            "validation",
            public=True,
        )
    return report.model_copy(update={"promotion_ready": ready})
