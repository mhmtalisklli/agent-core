"""Source-scoped observations that do not feed the prediction pipeline."""

import json
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from hashlib import sha256
from io import TextIOWrapper
from typing import TYPE_CHECKING, Any, TextIO
from zipfile import ZipFile

from agentcore.contracts import Contract
from agentcore.domains.football.contracts import Player, SourceObservation, Squad
from agentcore.domains.football.providers import HTTPFootballProvider, ProviderFault, team
from agentcore.domains.football.research.store import ResearchStore

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService


class SquadSnapshot(Contract):
    competition: str
    season: str
    squads: list[Squad]


def football_data_squads(payload: Any, competition: str, season: str, url: str) -> SquadSnapshot:
    now = datetime.now(UTC)
    rows = payload["teams"]
    if not 1 <= len(rows) <= 50 or payload["count"] != len(rows):
        raise ProviderFault("invalid_squad_response")
    if payload["season"]["startDate"][:4] != season[:4]:
        raise ProviderFault("invalid_squad_season")
    return SquadSnapshot(
        competition=competition,
        season=season,
        squads=[
            Squad(
                team=team(row["name"]).model_copy(update={"id": str(row["id"])}),
                players=[Player(id=str(p["id"]), name=p["name"]) for p in row["squad"]]
                if row.get("squad")
                else None,
                source=SourceObservation(
                    provider="football_data",
                    source_id=str(row["id"]),
                    url=url,
                    retrieved_at=now,
                    published_at=datetime.fromisoformat(row["lastUpdated"])
                    if row.get("lastUpdated")
                    else None,
                ),
            )
            for row in rows
        ],
    )


async def squads(football: "FootballService", competition: str) -> dict[str, int]:
    code = football.enabled[competition].sources.get("football_data")
    if not code:
        raise ProviderFault("coverage_unavailable")
    adapter = HTTPFootballProvider("football_data", football.repository, approved=True)
    raw, url = await adapter._get(f"/v4/competitions/{code}/teams", {})
    try:
        snapshot = football_data_squads(raw, competition, football.current, url)
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, ProviderFault):
            raise
        raise ProviderFault("invalid_squad_response") from None
    at = snapshot.squads[0].source.retrieved_at
    with football.repository.sessions.begin() as db:
        ResearchStore.put(
            db,
            f"squads:{competition}:{at.isoformat()}",
            "squad_snapshot",
            snapshot.model_dump(mode="json"),
            at,
        )
    return {
        "teams": len(snapshot.squads),
        "squads": sum(item.players is not None for item in snapshot.squads),
        "players": len({p.id for item in snapshot.squads for p in item.players or []}),
        **adapter.quota,
    }


class ArchiveMatch(Contract):
    competition: str
    season: str
    source: SourceObservation
    definitions: str
    by_team: dict[str, dict[str, int]]
    events: int


def wyscout_statistics(events: Iterable[Any], competition: str, season: str) -> list[ArchiveMatch]:
    """Preserve Wyscout tags and count only first and second half events."""
    counts: dict[int, dict[int, Counter[str]]] = {}
    seen: set[int] = set()
    now = datetime.now(UTC)
    for event in events:
        if event["matchPeriod"] not in {"1H", "2H"} or event["id"] in seen:
            continue
        seen.add(event["id"])
        by_team = counts.setdefault(event["matchId"], {})
        totals = by_team.setdefault(event["teamId"], Counter())
        totals["events"] += 1
        name = event["eventName"]
        subtype = event["subEventName"]
        tags = {tag["id"] for tag in event["tags"]}
        if name == "Shot" or subtype in {"Free kick shot", "Penalty"}:
            totals["shots"] += 1
            if 1801 in tags or (101 in tags and 102 not in tags):
                totals["shots_on_target_tagged"] += 1
        if name == "Pass":
            totals["passes"] += 1
        if name == "Foul":
            totals["fouls"] += 1
        if subtype == "Corner":
            totals["corners"] += 1
        totals["yellow_cards_tagged"] += 1702 in tags
        totals["red_cards_tagged"] += 1701 in tags
    return [
        ArchiveMatch(
            competition=competition,
            season=season,
            source=SourceObservation(
                provider="wyscout",
                source_id=str(match),
                url="https://doi.org/10.6084/m9.figshare.7770599",
                retrieved_at=now,
            ),
            definitions="wyscout-v1-regulation-event-tags",
            by_team={str(key): dict(value) for key, value in teams.items()},
            events=sum(value["events"] for value in teams.values()),
        )
        for match, teams in sorted(counts.items())
    ]


def archive_events(stream: TextIO) -> Iterator[dict[str, Any]]:
    """Read the downloaded JSON array without materializing a whole season in memory."""
    decoder = json.JSONDecoder()
    buffer = ""
    marker = "["
    while True:
        buffer = buffer.lstrip()
        if len(buffer) < 65536:
            buffer += stream.read(65536)
            buffer = buffer.lstrip()
        if marker == "," and buffer.startswith("]"):
            if buffer[1:].strip() or stream.read(1).strip():
                raise ProviderFault("invalid_archive_trailing_data")
            return
        if not buffer.startswith(marker):
            raise ProviderFault("invalid_archive_array")
        buffer = buffer[1:].lstrip()
        try:
            value, end = decoder.raw_decode(buffer)
        except ValueError:
            raise ProviderFault("invalid_archive_event") from None
        if not isinstance(value, dict):
            raise ProviderFault("invalid_archive_event")
        yield value
        buffer = buffer[end:]
        marker = ","


def import_wyscout(football: "FootballService", archive: str) -> dict[str, int]:
    manifests = {
        "events_England.json": "eng_pl",
        "events_France.json": "fra_l1",
        "events_Germany.json": "deu_bl",
        "events_Italy.json": "ita_sa",
        "events_Spain.json": "esp_ll",
    }
    out = {}
    with ZipFile(archive) as source:
        for member, competition in manifests.items():
            entry = source.getinfo(member)
            if entry.file_size > 200_000_000:
                raise ProviderFault("archive_member_limit")
            evidence = sha256()
            with source.open(entry) as member_bytes:
                while chunk := member_bytes.read(65536):
                    evidence.update(chunk)
            batch = f"wyscout:{competition}:{evidence.hexdigest()}"
            with football.repository.sessions() as db:
                from agentcore.domains.football.research.store import ResearchRow

                if db.get(ResearchRow, batch) is not None:
                    continue
            with TextIOWrapper(source.open(entry), encoding="utf-8") as events:
                rows = wyscout_statistics(archive_events(events), competition, "2017-18")
            if not 1 <= len(rows) <= 400:
                raise ProviderFault("invalid_archive_coverage")
            now = datetime.now(UTC)
            with football.repository.sessions.begin() as db:
                for row in rows:
                    ResearchStore.put(
                        db,
                        f"{batch}:{row.source.source_id}",
                        "archive_statistics",
                        row.model_dump(mode="json"),
                        now,
                    )
                ResearchStore.put(
                    db,
                    batch,
                    "archive_manifest",
                    {
                        "competition": competition,
                        "season": "2017-18",
                        "matches": len(rows),
                        "license": "CC BY 4.0",
                        "retrieved_at": now.isoformat(),
                    },
                    now,
                )
            out[competition] = len(rows)
    return out
