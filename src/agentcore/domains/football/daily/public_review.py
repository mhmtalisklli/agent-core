"""Cloud interpretation chooses emphasis from independently sourced public history."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from pydantic import Field, JsonValue
from sqlalchemy import select

from agentcore.contracts import Contract
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.repositories import ObservationRow, identity
from agentcore.domains.football.research.service import Research
from agentcore.providers.base import ChatMessage, DataClass, ProviderError, ProviderRequest
from agentcore.providers.router import ModelRouter

if TYPE_CHECKING:
    from agentcore.domains.football.daily.service import DailyRun


class Emphasis(Contract):
    match: int = Field(ge=1, le=6)
    focus: Literal["form", "scoring", "sample"]


class Review(Contract):
    items: list[Emphasis] = Field(min_length=1, max_length=6)


class PublicSample(Contract):
    match: int
    clubs: tuple[str, str]
    home: dict[str, int]
    away: dict[str, int]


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
    key = f"public-review:{run.record_key}"
    with research.repository.sessions() as db:
        from agentcore.domains.football.research.store import ResearchRow

        found = db.get(ResearchRow, key)
        if found:
            saved = found.data.get("lines")
            return (
                [line for line in saved if isinstance(line, str)] if isinstance(saved, list) else []
            )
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
        return []
    request = ProviderRequest(
        model="",
        model_version="",
        explicit_model=model,
        correlation_id=correlation,
        prompt_version="public-football-history-review-v1",
        data_class=DataClass.PUBLIC,
        public_sharing_approved=True,
        native_read_plan=True,
        schema_=Review.model_json_schema(),
        messages=(
            ChatMessage(
                role="system",
                content="Use submit_read_plan. Pick a focus per match: form for differing win "
                "counts, scoring for differing goal totals, sample for small or mixed evidence. "
                "Return indices and focus only. Do not invent data or recommend bets.",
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
    except ProviderError:
        return []
    result: dict[int, str] = {}
    for item in decision.items:
        if item.match > len(evidence) or item.match in result:
            continue
        data = evidence[item.match - 1]
        home, away = data.home, data.away
        prefix = " – ".join(data.clubs) + ": "
        sample_size = f"açık kaynakta {home['matches']}/{away['matches']} maç"
        if item.focus == "form":
            detail = f"{sample_size}, galibiyet {home['wins']}/{away['wins']}."
        elif item.focus == "scoring":
            detail = f"{sample_size}, toplam gol {home['goals']}/{away['goals']}."
        else:
            detail = f"{sample_size}. Örneklem dar; maç günü kadrosu bu ölçümün dışında."
        result[item.match] = prefix + detail
    if not result:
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
                    item.model_dump(mode="json") for item in decision.items if item.match in result
                ),
                "lines": list[JsonValue](result.values()),
            },
            datetime.now(UTC),
        )
    return list(result.values())
