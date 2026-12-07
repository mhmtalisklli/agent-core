"""Fixture-scoped contributions from existing football evidence services."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Literal

from pydantic import JsonValue, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentcore.contracts import Contract
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.evidence import Finding
from agentcore.domains.football.daily.scenarios import ScenarioReview
from agentcore.domains.football.pitch_identity import normalized_club
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.store import ResearchRow
from agentcore.domains.football.supplemental import SquadSnapshot

NEWS_SOURCE_BLOCKER = "Otomatik kullanım izni doğrulanmış resmî feed yok."


class Contribution(Contract):
    specialist: Literal["team", "source_research", "context", "news", "statistics", "scenarios"]
    status: Literal["verified", "no_evidence", "blocked", "abstained"]
    fields: tuple[str, ...] = ()
    note: str | None = None


def squad_snapshots(
    db: Session, season: str, cutoff: datetime
) -> dict[str, dict[str, tuple[str, datetime, int]]]:
    snapshots: dict[str, dict[str, tuple[str, datetime, int]]] = {}
    rows = db.scalars(
        select(ResearchRow)
        .where(
            ResearchRow.kind == "squad_snapshot",
            ResearchRow.created_at <= cutoff,
            ResearchRow.data["season"].astext == season,
        )
        .order_by(ResearchRow.created_at.desc(), ResearchRow.key)
        .limit(30)
    )
    for row in rows:
        try:
            snapshot = SquadSnapshot.model_validate(row.data)
        except ValidationError:
            continue
        if snapshot.competition in snapshots:
            continue
        snapshots[snapshot.competition] = {
            normalized_club(squad.team.name): (
                row.key,
                squad.source.retrieved_at,
                len(squad.players),
            )
            for squad in snapshot.squads
            if squad.players and squad.source.retrieved_at <= cutoff
        }
    return snapshots


def contextual_findings(
    fixture: Fixture,
    observed_at: datetime,
    squads: Mapping[str, tuple[str, datetime, int]],
) -> list[Finding]:
    findings = [
        Finding(
            factor="competition_context",
            specialist="context",
            source=f"canonical:{identity(fixture)}",
            observed_at=observed_at,
            status="verified",
            value={"season": fixture.season, "stage": fixture.stage},
        )
    ]
    home = squads.get(normalized_club(fixture.home.name))
    away = squads.get(normalized_club(fixture.away.name))
    if home and away:
        findings.append(
            Finding(
                factor="registered_squads",
                specialist="source_research",
                source=f"{home[0]}|{away[0]}",
                observed_at=max(home[1], away[1]),
                status="verified",
                value=list[JsonValue]((home[2], away[2])),
            )
        )
    return findings


def contribution_record(
    findings: Sequence[Finding], probabilities: bool, scenario: ScenarioReview | None = None
) -> list[Contribution]:
    groups = {
        "team": {"recent_form", "home_away", "opponent_strength", "scoring"},
        "source_research": {
            "registered_squads",
            "starting_lineups",
            "formation",
            "venue",
            "referee",
        },
        "context": {"competition_context", "rest_days", "congestion"},
    }
    actual = {item.factor for item in findings if item.status == "verified"}
    team = tuple(sorted(actual & groups["team"]))
    sources = tuple(sorted(actual & groups["source_research"]))
    context = tuple(sorted(actual & groups["context"]))
    result = [
        Contribution(specialist="team", status="verified" if team else "no_evidence", fields=team),
        Contribution(
            specialist="source_research",
            status="verified" if sources else "no_evidence",
            fields=sources,
        ),
        Contribution(
            specialist="context", status="verified" if context else "no_evidence", fields=context
        ),
        Contribution(specialist="news", status="blocked", note=NEWS_SOURCE_BLOCKER),
        Contribution(
            specialist="statistics",
            status="verified" if probabilities else "abstained",
            fields=("goal_model",) if probabilities else (),
        ),
    ]
    if scenario is not None:
        fields = tuple(
            name
            for name, used in (
                ("opponent_analogues", any(team.analogues for team in scenario.teams)),
                ("historical_formations", any(team.followed_shapes for team in scenario.teams)),
                ("shot_quality", any(team.xg_for for team in scenario.teams)),
                ("historical_starters", any(team.starting_frequency for team in scenario.teams)),
                ("historical_counts", any(team.corners or team.shots for team in scenario.teams)),
            )
            if used
        )
        result.append(
            Contribution(
                specialist="scenarios",
                status="verified" if fields else "no_evidence",
                fields=fields,
                note="Tarihsel karşılaştırma. Olasılık hesabına düzeltme uygulanmadı.",
            )
        )
    return result
