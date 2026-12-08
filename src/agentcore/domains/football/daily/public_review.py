"""Cloud interpretation chooses emphasis from independently sourced public history."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from pydantic import Field, JsonValue, TypeAdapter, ValidationError
from sqlalchemy import select

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.repositories import ObservationRow, identity
from agentcore.domains.football.research.service import Research
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.providers.base import ChatMessage, DataClass, ProviderError, ProviderRequest
from agentcore.providers.router import ModelRouter

if TYPE_CHECKING:
    from agentcore.domains.football.daily.service import DailyRun


class Emphasis(Contract):
    match: int = Field(ge=1, le=6)
    focus: Literal["form", "scoring", "sample"]
    scenario: Literal["recent_form_continues", "variation"] | None = None


class Review(Contract):
    items: list[Emphasis] = Field(min_length=1, max_length=6)


class LocalEvaluation(Contract):
    match: int = Field(ge=1, le=4)
    focus: Literal["workload", "schedule", "incentives", "opponent"]


async def review_local_context(
    run: DailyRun,
    research: Research,
    router: ModelRouter,
    owner: UUID,
    correlation: UUID,
) -> list[str]:
    if not run.record_key:
        return []
    key = f"local-context:{run.record_key}"
    with research.repository.sessions() as db:
        saved = db.get(ResearchRow, key)
        if saved and isinstance(lines := saved.data.get("lines"), list):
            return [line for line in lines if isinstance(line, str)]
    local = next(
        (model for model in router.catalog.for_agent("master") if model.provider == "ollama"), None
    )
    if local is None:
        return []
    categories = {
        "workload": ("played_minutes14", "prior_shot_activity"),
        "schedule": ("next_rest_hours", "upcoming_higher_rated"),
        "incentives": ("qualification_swing", "aggregate_deficit"),
        "opponent": ("previous_opponent_elo", "next_opponent_elo"),
    }
    evidence: dict[int, dict[str, dict[str, float]]] = {}
    matches = [m for m in run.rows if m.probabilities and m.factor_review][:4]
    for index, match in enumerate(matches, 1):
        assert match.factor_review is not None
        values = match.factor_review.vector.inputs()
        evidence[index] = {
            name: {k: round(v, 1) for k, v in values.items() if k.rsplit(".", 1)[-1] in features}
            for name, features in categories.items()
        }
    if not any(any(v.values()) for v in evidence.values()):
        return []
    request = ProviderRequest(
        model="",
        model_version="",
        explicit_model=local.id,
        correlation_id=correlation,
        prompt_version="local-football-context-v1",
        context_limit=3072,
        output_limit=128,
        data_class=DataClass.INTERNAL,
        budget_class="scheduled_research",
        schema_=LocalEvaluation.model_json_schema(),
        messages=(
            ChatMessage(
                role="system",
                content="Select a match and one nonempty focus with the most material uncertainty. "
                "Use observed minutes for workload and rules for context. Return JSON only.",
            ),
            ChatMessage(role="user", content=json.dumps(evidence, separators=(",", ":"))),
        ),
    )
    try:
        selected = await router.interpret(
            owner, request, LocalEvaluation.model_validate, agent="master", single_attempt=True
        )
    except ProviderError as error:
        with research.repository.sessions.begin() as db:
            ResearchStore.put(
                db,
                key,
                "daily_local_review",
                {"record": run.record_key, "status": error.code.value},
                datetime.now(UTC),
            )
        return []
    selected_values = evidence.get(selected.match, {}).get(selected.focus)
    if not selected_values:
        return []
    names = " – ".join(matches[selected.match - 1].opposition)
    labels = {
        "workload": "Geçmiş oynama süresi ve maç temposu",
        "schedule": "Sıradaki fikstür ve dinlenme",
        "incentives": "Puan veya tur senaryosu",
        "opponent": "Rakip gücü",
    }
    hypotheses = {
        "workload": "rotation_after_observed_workload",
        "schedule": "rotation_before_difficult_fixture",
        "incentives": "match_behavior_under_qualification_bounds",
        "opponent": "response_to_opponent_strength",
    }
    output = [f"{names} · {labels[selected.focus]}. Bu etkenin maçtaki etkisi henüz doğrulanmadı."]
    with research.repository.sessions.begin() as db:
        ResearchStore.put(
            db,
            key,
            "daily_local_review",
            {
                "record": run.record_key,
                "status": "validated",
                "provider": "ollama",
                "model": local.id,
                "selection": selected.model_dump(mode="json"),
                "verified_inputs": dict(selected_values),
                "hypothesis": hypotheses[selected.focus],
                "lines": list[JsonValue](output),
            },
            datetime.now(UTC),
        )
    return output


class PublicSample(Contract):
    match: int
    clubs: tuple[str, str]
    home: dict[str, int]
    away: dict[str, int]


def render_review(evidence: list[PublicSample], items: list[Emphasis]) -> list[str]:
    selections = {item.match: item for item in reversed(items)}
    lines = []
    for match in evidence:
        selection = selections.get(match.match)
        if selection is None:
            continue
        home_name, away_name = match.clubs
        home, away = match.home, match.away
        if not {"matches", "wins", "goals"}.issubset(home.keys() & away.keys()):
            continue
        if selection.focus == "form":
            home_result = f"{home['wins']} galibiyet aldı" if home["wins"] else "galibiyet alamadı"
            away_result = f"{away['wins']} galibiyet aldı" if away["wins"] else "galibiyet alamadı"
            line = (
                f"{home_name}, incelenen {home['matches']} maçta {home_result}. "
                f"{away_name}, {away['matches']} maçta {away_result}."
            )
        elif selection.focus == "scoring":
            line = (
                f"{home_name}, incelenen {home['matches']} maçta {home['goals']} gol attı. "
                f"{away_name}, {away['matches']} maçta {away['goals']} gol attı."
            )
        else:
            line = (
                f"{home_name} için {home['matches']}, {away_name} için "
                f"{away['matches']} maç incelendi. "
                "Bu örneklem güçlü bir sonuç çıkarmak için küçük."
            )
        lines.append(line)
    if lines and any(item.scenario is not None for item in selections.values()):
        lines.append(
            "Geçmiş form bir karşılaştırma noktası. Kadro ve diziliş değişirse ağırlığı azalır."
        )
    return lines


def render_saved_review(data: Payload) -> list[str]:
    try:
        evidence = TypeAdapter(list[PublicSample]).validate_python(data.get("evidence"))
        items = TypeAdapter(list[Emphasis]).validate_python(data.get("focus"))
    except ValidationError:
        return []
    return render_review(evidence, items)


def public_source(item: Fixture) -> bool:
    return (
        item.source.provider == "openfootball"
        and item.corroboration is None
        and item.source.url.startswith("https://raw.githubusercontent.com/openfootball/")
    )


def sample(club: str, rows: list[Fixture]) -> dict[str, int]:
    form = [
        (row.result.home, row.result.away)
        if row.home.id == club
        else (row.result.away, row.result.home)
        for row in reversed(rows)
        if row.result is not None and club in {row.home.id, row.away.id}
    ][:5]
    return {
        "matches": len(form),
        "wins": sum(scored > conceded for scored, conceded in form),
        "goals": sum(scored for scored, _ in form),
    }


async def review_public_history(
    run: DailyRun,
    research: Research,
    router: ModelRouter,
    model: str,
    owner: UUID,
    correlation: UUID,
) -> list[str]:
    if not run.record_key:
        return []
    key = f"public-review-v2:{run.record_key}"
    with research.repository.sessions() as db:
        found = db.get(ResearchRow, key)
        if found:
            return render_saved_review(found.data)
    groups: dict[str, list[Fixture]] = {}
    with research.repository.sessions() as db:
        query = (
            select(ObservationRow.payload)
            .where(
                ObservationRow.competition.in_({item.competition for item in run.rows}),
                ObservationRow.observed_at <= run.start,
                ObservationRow.provider == "openfootball",
                ObservationRow.payload["corroboration"].astext.is_(None),
            )
            .distinct(ObservationRow.identity)
            .order_by(ObservationRow.identity, ObservationRow.revision.desc())
        )
        for payload in db.scalars(query):
            public_fixture = Fixture.model_validate(payload)
            if public_source(public_fixture):
                groups.setdefault(public_fixture.competition, []).append(public_fixture)
    evidence: list[PublicSample] = []
    for match in run.rows[:6]:
        rows = groups.get(match.competition, [])
        fixture = next(
            (row for row in rows if identity(row) == match.fixture and public_source(row)), None
        )
        if fixture is None:
            continue
        eligible = sorted(
            (
                row
                for row in rows
                if row.source_date < run.start.date() and public_source(row) and row.result
            ),
            key=lambda row: row.source_date,
        )
        home, away = sample(fixture.home.id, eligible), sample(fixture.away.id, eligible)
        if min(home["matches"], away["matches"]) < 2:
            continue
        evidence.append(
            PublicSample(
                match=len(evidence) + 1,
                clubs=(fixture.home.name, fixture.away.name),
                home=home,
                away=away,
            )
        )
    if not evidence:
        record_skip(research, run.record_key, "no_eligible_public_evidence")
        return []
    request = ProviderRequest(
        model="",
        model_version="",
        explicit_model=model,
        correlation_id=correlation,
        prompt_version="public-football-history-review-v2",
        context_limit=2048,
        output_limit=384,
        data_class=DataClass.PUBLIC,
        public_sharing_approved=True,
        native_read_plan=True,
        budget_class="scheduled_research",
        schema_={
            "type": "object",
            "required": ["items"],
            "properties": {
                "items": {
                    "type": "array",
                    "maxItems": len(evidence),
                    "items": {
                        "type": "object",
                        "required": ["match", "focus", "scenario"],
                        "properties": {
                            "match": {"type": "integer", "minimum": 1, "maximum": len(evidence)},
                            "focus": {"type": "string", "enum": ["form", "scoring", "sample"]},
                            "scenario": {
                                "type": "string",
                                "enum": ["recent_form_continues", "variation"],
                            },
                        },
                    },
                },
            },
        },
        messages=(
            ChatMessage(
                role="system",
                content="Use submit_read_plan. Pick a focus per match: form for differing win "
                "counts, scoring for differing goal totals, sample for small or mixed evidence. "
                "Choose recent_form_continues or variation as a conditional scenario. "
                "Return match index, focus and scenario. "
                "Do not invent facts, players, effects or bets.",
            ),
            ChatMessage(
                role="user",
                content=json.dumps(
                    [item.model_dump(mode="json") for item in evidence], ensure_ascii=False
                ),
            ),
        ),
    )
    try:
        decision = await router.interpret(
            owner, request, Review.model_validate, agent="football_analysis", single_attempt=True
        )
    except ProviderError as exc:
        record_skip(research, run.record_key, exc.code.value)
        return []
    lines = render_review(evidence, decision.items)
    if not lines:
        record_skip(research, run.record_key, "no_grounded_selections")
        return []
    store = research.store
    with research.repository.sessions.begin() as db:
        store.put(
            db,
            key,
            "daily_cloud_review",
            {
                "run": run.record_key,
                "model": model,
                "sources": "openfootball-primary-only",
                "evidence": list[JsonValue](item.model_dump(mode="json") for item in evidence),
                "focus": list[JsonValue](
                    item.model_dump(mode="json")
                    for item in decision.items
                    if 1 <= item.match <= len(evidence)
                ),
                "lines": list[JsonValue](lines),
            },
            datetime.now(UTC),
        )
    return lines


def record_skip(research: Research, run: str, reason: str) -> None:
    with research.repository.sessions.begin() as db:
        research.store.put(
            db,
            f"cloud-skip:{run}:{reason}",
            "daily_cloud_skip",
            {"run": run, "reason": reason},
            datetime.now(UTC),
        )
