"""Append-only calendar snapshots for reviewed cup competitions."""

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from agentcore.contracts import Payload
from agentcore.domains.football.additional import openliga_fixture
from agentcore.domains.football.contracts import Fixture, Team
from agentcore.domains.football.providers import HTTPFootballProvider, ProviderFault
from agentcore.domains.football.research.store import ResearchRow, ResearchStore

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

SNAPSHOT = "open_cup_calendar"
RECEIPT = "open_cup_calendar_fetch"
COMPETITION = "cup_deu_dfb"
CODE = "dfb"


def normalize(raw: Any, season: str, url: str, seen: datetime) -> list[Fixture]:
    if season != "2026-27" or not isinstance(raw, list) or not 1 <= len(raw) <= 63:
        raise ProviderFault("cup_scope_unverified")
    try:
        result: list[Fixture] = []
        identifiers: set[int] = set()
        for row in raw:
            if (
                row["leagueId"] != 4945
                or row["leagueShortcut"] != CODE
                or type(row["matchIsFinished"]) is not bool
                or type(row["matchID"]) is not int
                or row["matchID"] in identifiers
            ):
                raise ProviderFault("cup_scope_unverified")
            identifiers.add(row["matchID"])
            home, away = row["team1"], row["team2"]
            if (
                not all(type(club["teamId"]) is int and club["teamId"] > 0 for club in (home, away))
                or home["teamId"] == away["teamId"]
            ):
                continue
            item = openliga_fixture(row, COMPETITION, season, url, seen)
            assert item.kickoff is not None
            if item.status == "finished" and item.kickoff >= seen:
                raise ProviderFault("cup_result_precedes_kickoff")
            if item.status != "finished" and item.kickoff > seen:
                item = item.model_copy(update={"status": "scheduled"})
            result.append(
                item.model_copy(
                    update={
                        "stage": str(row["matchID"]),
                        "home": Team(id=f"openligadb:{home['teamId']}", name=item.home.name),
                        "away": Team(id=f"openligadb:{away['teamId']}", name=item.away.name),
                    }
                )
            )
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ProviderFault("cup_payload_invalid") from None
    return result


def schedule_payload(fixtures: list[Fixture]) -> list[Payload]:
    # Ignore retrieval time for same-content detection without changing stored provenance.
    return [item.model_dump(mode="json", exclude={"source": {"retrieved_at"}}) for item in fixtures]


async def refresh(football: "FootballService") -> Payload:
    if football.current != "2026-27":
        return {"state": "cup_season_unverified"}
    now = datetime.now(UTC)
    sessions = football.repository.sessions
    with sessions() as db:
        prior = db.scalar(
            select(ResearchRow.key)
            .where(
                ResearchRow.kind == RECEIPT,
                ResearchRow.created_at >= now - timedelta(hours=12),
            )
            .limit(1)
        )
    if prior:
        return {"state": "recently_checked"}
    client = HTTPFootballProvider("openligadb", football.repository)
    fixtures = []
    try:
        raw, source = await client._get(f"/getmatchdata/{CODE}/{football.current[:4]}", {})
        seen = datetime.now(UTC)
        fixtures = normalize(raw, football.current, source, seen)
        state = "observed"
    except ProviderFault as err:
        state = str(err)
        seen = datetime.now(UTC)
    output: Payload = {
        "state": state,
        "fixtures": len(fixtures),
        "scheduled": sum(item.status == "scheduled" for item in fixtures),
        "finished": sum(item.status == "finished" for item in fixtures),
    }
    with sessions.begin() as db:
        previous = db.scalar(
            select(ResearchRow)
            .where(ResearchRow.kind == SNAPSHOT)
            .order_by(ResearchRow.created_at.desc())
            .limit(1)
        )
        if fixtures:
            facts = schedule_payload(fixtures)
            if not previous or previous.data.get("schedule") != facts:
                ResearchStore.put(
                    db,
                    f"cup-calendar:{CODE}:{seen.isoformat()}",
                    SNAPSHOT,
                    {
                        "competition": COMPETITION,
                        "season": football.current,
                        "schedule": list(facts),
                        "fixtures": [item.model_dump(mode="json") for item in fixtures],
                    },
                    seen,
                )
        ResearchStore.put(db, f"cup-fetch:{CODE}:{seen.isoformat()}", RECEIPT, output, seen)
    return output
