"""Research over independently licensed facts and protected local evidence."""

from __future__ import annotations

import asyncio
import json
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import isfinite
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from pydantic import Field, JsonValue
from sqlalchemy import select

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.public_review import public_source
from agentcore.domains.football.pitch_identity import normalized_club
from agentcore.domains.football.repositories import ObservationRow, identity
from agentcore.domains.football.research.features import label
from agentcore.domains.football.research.shot_tempo import (
    CENTERED,
    MEAN_SHIFT,
    REFERENCE,
    UNCENTERED,
)
from agentcore.domains.football.research.store import ResearchRow
from agentcore.providers.base import ChatMessage, DataClass, ProviderError, ProviderRequest
from agentcore.providers.efficiency import decision, digest
from agentcore.providers.router import RoutedAttempt

if TYPE_CHECKING:
    from agentcore.domains.football.daily.service import DailyRun
    from agentcore.domains.football.research.service import Research

TOPICS = {
    "prior_effort": "earlier_intensity_and_performance",
    "rotation": "upcoming_difficulty_and_rotation",
    "decisive_fixture": "upcoming_decisive_match_and_attack",
    "qualified_rotation": "qualified_or_eliminated_and_lineup",
    "draw_tactics": "draw_suffices_and_tactics",
    "must_win": "must_win_and_shots",
    "aggregate_pressure": "aggregate_deficit_and_pressure",
    "goal_difference": "goal_difference_and_attack",
    "discipline": "stakes_and_discipline",
    "squad_depth": "squad_depth_and_workload",
    "minutes": "previous_minutes_and_participation",
    "opponent_strength": "relative_strength_and_effort",
    "crossing_defence": "crossing_and_defence",
    "attacking_blocks": "attacking_pressure_and_blocks",
    "referee_discipline": "refereeing_and_discipline",
    "manager_rotation": "manager_and_rotation",
    "drift": "seasonal_and_form_drift",
}
ERROR_METHODS = {
    "pooled_poisson": "one count rate across competitions",
    "competition_poisson": "an independent rate for each competition",
    "shrunk_competition_poisson": "competition rates regularized toward a shared mean",
    "shrunk_competition_nb": "same regularized rates with count overdispersion",
    "historical_context": "test added pre-match information against a count reference",
    "red_card_zero_mixture": "test excess zero events at a comparable count mean",
    REFERENCE: "Poisson reference selected before the test using earlier validation",
    MEAN_SHIFT: "Poisson with the same mean increase as the shared shot-tempo mixture",
    CENTERED: "shot-count mixture with extra dispersion and unchanged mean",
    UNCENTERED: "shot-count mixture with both extra dispersion and a higher mean",
}
DIAGNOSTIC_METHOD = "paired-diagnosis-v2"
REFERENCE_METHODS = {
    "pooled_poisson": "competition_poisson",
    "competition_poisson": "pooled_poisson",
    "shrunk_competition_poisson": "competition_poisson",
    "shrunk_competition_nb": "shrunk_competition_poisson",
    "historical_context": "shrunk_competition_nb",
    "red_card_zero_mixture": "shrunk_competition_poisson",
    CENTERED: REFERENCE,
    UNCENTERED: MEAN_SHIFT,
    MEAN_SHIFT: REFERENCE,
    REFERENCE: "pooled_poisson",
}

TARGETS = (
    "result",
    "total_goals",
    "first_half_goals",
    "corners",
    "yellow_cards",
    "red_cards",
    "shots",
    "shots_on_target",
)
LOCAL_FIELDS = frozenset(
    {
        "previous_opponent_elo",
        "next_opponent_elo",
        "next_rest_hours",
        "played_minutes14",
        "prior_shot_activity",
        "prior_aerial_duels",
        "qualification_swing",
        "aggregate_deficit",
        "prior_extra_minutes",
        "starter_minutes",
        "next_rank_margin",
    }
)
UNSUPPORTED_TEXT = re.compile(r"\d|%|https?://|@|\b(?:bahis|banko|kupon|stake|bet|odds)\b", re.I)
CONDITIONAL = re.compile(r"Eğer [^,;.!?\n]{8,90}, [^,;.!?\n]{8,100}\.", re.I)
POSSIBLE = re.compile(r"(?:olabilir|abilir|ebilir|olası)\.$", re.I)
BATCH_SIZE = 3
MAX_DAILY_BATCHES = 4


class Hypothesis(Contract):
    item: int
    evidence: list[int] = Field(min_length=1, max_length=4)
    interpretation: str = Field(min_length=16, max_length=200)
    alternative: str = Field(min_length=16, max_length=180)
    target: str
    test: str
    alternative_test: str | None = Field(default=None, exclude_if=lambda value: value is None)


class Analysis(Contract):
    findings: list[Hypothesis] = Field(min_length=1, max_length=BATCH_SIZE)


@dataclass(frozen=True)
class Fact:
    evidence: Payload
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class Case:
    item: int
    scope: str
    facts: tuple[Fact, ...]

    def packet(self) -> Payload:
        return {
            "item": self.item,
            "facts": [{"id": index, **fact.evidence} for index, fact in enumerate(self.facts, 1)],
        }


def public_cases(run: DailyRun, research: Research) -> list[Case]:
    """Match clubs locally and send only results from an independently licensed origin."""
    clubs = {normalized_club(name) for row in run.rows for name in row.opposition}
    if not clubs:
        return []
    history: dict[str, list[Fixture]] = defaultdict(list)
    with research.repository.sessions() as db:
        query = research.repository.current(
            ObservationRow.provider == "openfootball",
            ObservationRow.observed_at <= run.start,
            ObservationRow.payload["status"].astext == "finished",
            ObservationRow.payload["corroboration"].astext.is_(None),
        ).order_by(ObservationRow.observed_at)
        for row in db.scalars(query.execution_options(yield_per=200)):
            fixture = Fixture.model_validate(row.payload)
            if (
                fixture.source_date >= run.start.date()
                or not public_source(fixture)
                or label(fixture) is None
            ):
                continue
            for team in (fixture.home, fixture.away):
                name = normalized_club(team.name)
                if name in clubs:
                    history[name].append(fixture)
    result = []
    for number, match in enumerate(run.rows, 1):
        facts = []
        for home, name in zip((True, False), match.opposition, strict=True):
            club = normalized_club(name)
            group = sorted(history.get(club, []), key=lambda row: (row.source_date, identity(row)))
            venue = [f for f in group if normalized_club((f.home if home else f.away).name) == club]
            for kind, fixtures in (("last_matches", group[-5:]), ("same_venue_role", venue[-6:])):
                if len(fixtures) < 2:
                    continue
                scores: list[JsonValue] = []
                for fixture in fixtures:
                    goals = label(fixture)
                    assert goals is not None
                    scores.append(
                        list[JsonValue](
                            goals if normalized_club(fixture.home.name) == club else goals[::-1]
                        )
                    )
                facts.append(
                    Fact(
                        {
                            "side": "home" if home else "away",
                            "sample": kind,
                            "last_date": fixtures[-1].source_date.isoformat(),
                            "scores_for_against": scores,
                        },
                        tuple(identity(item) for item in fixtures),
                    )
                )
        if facts:
            result.append(Case(number, match.fixture, tuple(facts)))
    return result


def local_cases(run: DailyRun) -> list[Case]:
    cases = []
    for number, match in enumerate(run.rows, 1):
        review = match.factor_review
        if not review:
            continue
        facts = []
        for side in ("home", "away"):
            values: Payload = {
                key.removeprefix(f"{side}."): round(value.value, 1)
                for key, value in review.vector.measures.items()
                if key.startswith(f"{side}.")
                and key.rsplit(".", 1)[-1] in LOCAL_FIELDS
                and value.available_at <= run.start
            }
            if values:
                facts.append(Fact({"side": side, "measured": values}))
        if facts:
            cases.append(Case(number, match.fixture, tuple(facts)))
    return cases


def schema() -> Payload:
    properties: Payload = {
        "item": {"type": "integer"},
        "evidence": {"type": "array", "items": {"type": "integer"}},
        "interpretation": {"type": "string"},
        "alternative": {"type": "string"},
        "target": {"type": "string", "enum": list[JsonValue](TARGETS)},
        "test": {"type": "string", "enum": list[JsonValue](TOPICS)},
    }
    return {
        "type": "object",
        "properties": {
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": properties,
                    "required": list[JsonValue](properties),
                    "additionalProperties": False,
                },
            }
        },
        "required": ["findings"],
        "additionalProperties": False,
    }


def diagnostic_schema(case: Case) -> Payload:
    catalog = case.facts[0].evidence.get("tests")
    choices = list[JsonValue](catalog) if isinstance(catalog, dict) else list[JsonValue](TOPICS)
    return {
        "type": "object",
        "properties": {"test": {"type": "string", "enum": choices}},
        "required": ["test"],
        "additionalProperties": False,
    }


def diagnostic(payload: Payload, case: Case) -> Analysis:
    from agentcore.domains.football.research.adaptive_study import TARGETS as ADAPTIVE_TARGETS

    fact = case.facts[0].evidence
    categories = fact.get("categories")
    catalog = fact.get("tests")
    available = catalog.keys() if isinstance(catalog, dict) else TOPICS.keys()
    if not isinstance(categories, list) or len(categories) != 1:
        raise ValueError("A diagnostic requires one local target")
    first, second, target = payload.get("test"), payload.get("alternative_test"), categories[0]
    if (
        set(payload) != {"test", "alternative_test"}
        or not isinstance(first, str)
        or not isinstance(second, str)
        or first == second
        or first not in available
        or second not in available
        or any(
            key not in TOPICS
            and key not in ERROR_METHODS
            and not re.fullmatch(r"discovery_[a-f0-9]{20}", key)
            for key in (first, second)
        )
        or not isinstance(target, str)
        or target not in {*TARGETS, *ADAPTIVE_TARGETS}
    ):
        raise ValueError(
            "A diagnostic must select two distinct experiments from the supplied catalog"
        )
    return Analysis(
        findings=[
            Hypothesis(
                item=case.item,
                evidence=[1],
                target=target,
                test=first,
                alternative_test=second,
                interpretation=f"Önerilen deney · {TOPICS.get(first, first)}",
                alternative=f"İkinci deney · {TOPICS.get(second, second)}",
            )
        ]
    )


def plan_diagnostic(payload: Payload, case: Case) -> Analysis:
    tests = case.facts[0].evidence.get("tests")
    selected = payload.get("test")
    if set(payload) != {"test"} or not isinstance(selected, str) or not isinstance(tests, dict):
        raise ValueError("Expected one experiment from the supplied catalog")
    choices = [key for key in tests if key != selected]
    if selected not in tests or not choices:
        raise ValueError("The selected experiment has no available comparison")
    reference = REFERENCE_METHODS.get(selected)
    if reference not in choices:
        reference = next(
            (
                key
                for key in sorted(choices)
                if isinstance(detail := tests[key], dict) and detail.get("measured") is True
            ),
            min(choices),
        )
    return diagnostic({"test": selected, "alternative_test": reference}, case)


def validate(payload: Payload, cases: Sequence[Case]) -> Analysis:
    result = Analysis.model_validate(payload)
    available = {case.item: set(range(1, len(case.facts) + 1)) for case in cases}
    if (
        len(result.findings) != len(cases)
        or {item.item for item in result.findings} != available.keys()
    ):
        raise ValueError("Every supplied case must have exactly one finding")
    for item in result.findings:
        case = next(candidate for candidate in cases if candidate.item == item.item)
        targets = case.facts[0].evidence.get("categories") if case.facts else None
        if (
            not set(item.evidence) <= available[item.item]
            or item.target not in TARGETS
            or (isinstance(targets, list) and item.target not in targets)
            or item.test not in TOPICS
            or item.alternative_test is not None
            or item.interpretation == item.alternative
            or UNSUPPORTED_TEXT.search(item.interpretation + " " + item.alternative)
            or any(
                not CONDITIONAL.fullmatch(note) or not POSSIBLE.search(note)
                for note in (item.interpretation, item.alternative)
            )
        ):
            raise ValueError(
                "Finding references unknown evidence, an invalid test or unsupported detail"
            )
    return result


Role = Literal["fixture", "independent", "restricted", "validation", "outcomes"]
PURPOSE = {
    "fixture": "Compare historical form, venue and scoring in the cases. Explain a tactical "
    "or participation scenario as a hypothesis, and identify what could reverse it.",
    "independent": "Act as an independent reviewer. Challenge noisy comparisons and identify a "
    "competing explanation or a better comparable historical case.",
    "restricted": "Use verified past minutes, previous and next opposition, rest and competition "
    "constraints to compare a rotation or tactical scenario with an alternative.",
    "validation": "Explain a plausible statistical weakness of each model group from the supplied "
    "evaluation conditions, and specify a competing explanation and a historical test.",
    "outcomes": "Investigate errors from original forecast and observed outcomes. Contrast a "
    "model weakness with a different plausible explanation. Avoid claiming a cause.",
}


def experiment_support(
    research: Research,
    cutoff: datetime,
    findings: Sequence[Hypothesis],
    *,
    comparison_record: str | None = None,
) -> Payload:
    with research.repository.sessions() as db:
        record = (
            db.get(ResearchRow, comparison_record)
            if comparison_record
            else db.scalar(
                select(ResearchRow)
                .where(ResearchRow.kind == "factor_challenger", ResearchRow.created_at <= cutoff)
                .order_by(ResearchRow.created_at.desc())
                .limit(1)
            )
        )
        if record and (
            record.kind
            not in {"factor_challenger", "factor_discovery", "forecast_error_experiment"}
            or record.created_at > cutoff
        ):
            record = None
    if record and record.kind == "forecast_error_experiment":
        measures = record.data.get("results")
        return {
            str(item.item): {
                "comparison_record": record.key,
                "target": item.target,
                "test": measures.get(item.test) if isinstance(measures, dict) else None,
                "alternative_test": measures.get(item.alternative_test or "")
                if isinstance(measures, dict)
                else None,
            }
            for item in findings
        }
    if record and record.kind == "factor_discovery":
        results: Payload = {}
        for kind in ("screened", "evaluated"):
            if isinstance(catalog := record.data.get(kind), dict):
                results.update(catalog)
        return {
            str(item.item): {
                "comparison_record": record.key,
                "target": item.target,
                "test": results.get(f"{item.target}:{item.test.removeprefix('discovery_')}"),
                "alternative_test": results.get(
                    f"{item.target}:{(item.alternative_test or '').removeprefix('discovery_')}"
                ),
            }
            for item in findings
        }
    metrics = record.data.get("metrics") if record else None
    counts = metrics.get("counts", {}) if isinstance(metrics, dict) else {}
    result: Payload = {}
    for item in findings:
        category = counts.get(item.target, {}) if isinstance(counts, dict) else {}
        effects = category.get("relationships", {}) if isinstance(category, dict) else {}
        topic = TOPICS.get(item.test, item.test)
        test = effects.get(topic) if isinstance(effects, dict) else None
        proof: Payload = {
            "test": topic,
            "target": item.target,
            "comparison_record": record.key if record else None,
            "held_out": test if isinstance(test, dict) else {"status": "unsupported"},
        }
        if item.alternative_test:
            second = TOPICS.get(item.alternative_test, item.alternative_test)
            alternative = effects.get(second) if isinstance(effects, dict) else None
            proof["alternative_test"] = second
            proof["alternative_held_out"] = (
                alternative if isinstance(alternative, dict) else {"status": "unsupported"}
            )
        result[str(item.item)] = proof
    return result


def measured_metric(value: JsonValue, support: str, metric: str) -> bool:
    if not isinstance(value, dict):
        return False
    count, loss = value.get(support), value.get(metric)
    return (
        type(count) is int
        and count > 0
        and isinstance(loss, int | float)
        and not isinstance(loss, bool)
        and isfinite(loss)
    )


def measured_comparison(value: JsonValue) -> bool:
    if not isinstance(value, dict):
        return False
    if value.get("status") == "evaluated_exploratory":
        loss = value.get("loss_delta")
        return isinstance(loss, int | float) and not isinstance(loss, bool) and isfinite(loss)
    return measured_metric(value, "n", "log_loss") or (
        measured_metric(value.get("validation"), "observed", "all_loss_delta")
        and measured_metric(value.get("calibration"), "observed", "all_loss_delta")
    )


def linked_findings(reproduced: JsonValue, *, paired: bool) -> int:
    if not isinstance(reproduced, dict):
        return 0
    return sum(
        measured_comparison(value.get("held_out", value.get("test")))
        and (
            not paired
            or measured_comparison(value.get("alternative_held_out", value.get("alternative_test")))
        )
        for value in reproduced.values()
        if isinstance(value, dict) and isinstance(value.get("comparison_record"), str)
    )


async def study_batch(
    research: Research,
    owner: UUID,
    correlation: UUID,
    key: str,
    cutoff: datetime,
    cases: Sequence[Case],
    role: Role,
    *,
    public: bool,
    avoid_provider: str | None = None,
    background: bool = False,
    comparison_record: str | None = None,
) -> Payload:
    router = research.router
    if not router or not cases:
        return {}
    with research.repository.sessions() as db:
        saved = db.get(ResearchRow, key)
        if saved:
            return saved.data
    packet = [case.packet() for case in cases]
    attempt_log: list[RoutedAttempt] = []
    output = None
    status = "completed"
    wire: Payload | list[Payload]
    category = ""
    if background:
        evidence = cases[0].facts[0].evidence
        tests = evidence.get("tests")
        targets = evidence.get("categories")
        category = str(targets[0]) if isinstance(targets, list) and targets else "unknown"
        short_tests = (
            {
                key: (
                    {
                        name: value[name]
                        for name in ("calculation", "relationship", "measured")
                        if name in value
                    }
                    if isinstance(value, dict)
                    else value
                )
                for key, value in tests.items()
            }
            if isinstance(tests, dict)
            else tests
        )
        wire = {
            name: evidence[name]
            for name in ("categories", "question", "application_gates")
            if evidence.get(name)
        }
        wire["tests"] = (
            {
                key: {field: item for field, item in value.items()}
                if isinstance(value, dict)
                else value
                for key, value in short_tests.items()
            }
            if isinstance(short_tests, dict)
            else short_tests
        )
        perspective = "Independently " if role == "independent" else ""
        instructions = perspective + (
            "select one test that isolates the mechanism asked about. Compare the same fixtures, "
            "label definitions, exposure and as-of cutoffs. Distinguish a shifted mean from "
            "dispersion, missing observations from zeros, and incremental inputs from model fit. "
            "Prefer measured evidence when equally relevant. Earlier fit and later held-out "
            "evaluation are separate. Return a JSON object with the single test key."
        )
    else:
        wire = packet
        instructions = (
            PURPOSE[role] + " One finding per item, with its supplied fact ids. "
            "Use two Turkish conditional sentences, 'Eğer …, …-abilir.' "
            "Pick a target and test. Scores refer to full time."
        )
    output_schema = diagnostic_schema(cases[0]) if background else schema()
    content = json.dumps(wire, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    source_digest = digest([wire, output_schema])
    try:
        async with asyncio.timeout(26 if public else 31):
            output = await router.interpret(
                owner,
                ProviderRequest(
                    model="",
                    model_version="",
                    prompt_version=f"football-{role}-{DIAGNOSTIC_METHOD}-{category}"
                    if background
                    else f"football-study-{role}-v3",
                    purpose=f"football_{role}_{category}"
                    if background
                    else f"football_{role}_synthesis",
                    evidence_fingerprint=source_digest if public and background else None,
                    research_task=digest(key.rsplit(":", 1)[0]) if background else digest(key),
                    correlation_id=correlation,
                    context_limit=3800,
                    output_limit=128 if background else 950 if public else 448,
                    data_class=DataClass.PUBLIC if public else DataClass.INTERNAL,
                    public_sharing_approved=public,
                    budget_class="background_research" if background else "scheduled_research",
                    schema_=output_schema,
                    messages=(
                        ChatMessage(
                            role="system",
                            content=instructions,
                        ),
                        ChatMessage(
                            role="user",
                            content=content,
                        ),
                    ),
                ),
                lambda value: (
                    plan_diagnostic(value, cases[0]) if background else validate(value, cases)
                ),
                agent="football_analysis",
                trace=attempt_log.append,
                avoid_provider=avoid_provider,
            )
    except ProviderError as error:
        status = error.code
    except TimeoutError:
        status = "timeout"
    result: Payload = {
        "role": role,
        "validation": DIAGNOSTIC_METHOD if background else "conditional_hypotheses_v2",
        "status": status,
        "cutoff": cutoff.isoformat(),
        "public": public,
        "cases": [
            {
                "fixture_or_scope": case.scope,
                "packet": case.packet(),
                "source_fixtures": [list[JsonValue](fact.sources) for fact in case.facts],
            }
            for case in cases
        ],
        "attempts": [row.model_dump(mode="json") for row in attempt_log],
    }
    if output:
        result["analysis"] = output.model_dump(mode="json")
        result["reproduction"] = experiment_support(
            research,
            cutoff,
            output.findings,
            comparison_record=comparison_record,
        )
    resolved = linked_findings(result.get("reproduction"), paired=background)
    result["compared_findings"] = resolved
    provider = next(
        (item.provider for item in attempt_log if item.outcome in {"validated", "cache_hit"}), None
    )
    if provider and resolved:
        decision(
            research.repository.sessions,
            "research_experiment_linked",
            role,
            provider=provider,
            extra={"resolved": resolved, "validation": result["validation"]},
        )
    with research.repository.sessions.begin() as db:
        research.store.put(db, key, "daily_ai_research", result, datetime.now(UTC))
    return result


async def investigate_run(
    run: DailyRun, research: Research, owner: UUID, correlation: UUID
) -> list[str]:
    if not run.record_key or not research.router:
        return []
    public = await asyncio.to_thread(public_cases, run, research)
    local = local_cases(run)
    key = f"ai-research-v2:{run.record_key}"
    covered: set[int] = set()
    reports = []
    first_provider = None
    start = datetime.now(UTC)
    for offset in range(0, min(len(public), BATCH_SIZE * MAX_DAILY_BATCHES), BATCH_SIZE):
        if datetime.now(UTC) - start > timedelta(seconds=54):
            break
        batch = public[offset : offset + BATCH_SIZE]
        report = await study_batch(
            research,
            owner,
            correlation,
            f"{key}:public:{offset}",
            run.start,
            batch,
            "fixture",
            public=True,
        )
        reports.append(report)
        if isinstance(report.get("analysis"), dict):
            covered.update(case.item for case in batch)
            attempts = report.get("attempts", [])
            if isinstance(attempts, list) and first_provider is None:
                first_provider = next(
                    (
                        str(a["provider"])
                        for a in attempts
                        if isinstance(a, dict) and a.get("outcome") in {"validated", "cache_hit"}
                    ),
                    first_provider,
                )
        elif report.get("status") in {"budget_exhausted", "busy", "timeout"}:
            break
    if (
        public
        and first_provider in {"gemini", "groq", "openrouter"}
        and datetime.now(UTC) - start < timedelta(seconds=54)
    ):
        reports.append(
            await study_batch(
                research,
                owner,
                correlation,
                f"{key}:independent",
                run.start,
                public[:2],
                "independent",
                public=True,
                avoid_provider=first_provider,
            )
        )
    if local and datetime.now(UTC) - start < timedelta(seconds=68):
        chosen = sorted(local, key=lambda case: (case.item in covered, -len(case.facts)))[:1]
        reports.append(
            await study_batch(
                research,
                owner,
                correlation,
                f"{key}:local",
                run.start,
                chosen,
                "restricted",
                public=False,
            )
        )
    lines = []
    for report in reports:
        if not isinstance(analysis := report.get("analysis"), dict):
            continue
        for item in Analysis.model_validate(analysis).findings:
            names = " – ".join(run.rows[item.item - 1].opposition)
            lines.append(
                f"{names} · araştırma hipotezi. {item.interpretation}"
                f" Alternatif açıklama. {item.alternative}"
            )
    return lines
