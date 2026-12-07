"""Reviewed keyless sources for private football research."""

from datetime import UTC, date, datetime
from typing import Any

from agentcore.domains.football.contracts import Competition, Fixture, SourceObservation
from agentcore.domains.football.providers import (
    HTTPFootballProvider,
    ProviderFault,
    score,
    team,
)

CHARTS = {"tur_sl": "turkey1"}
OPENLIGA = {"uefa_el": "uel2026", "deu_bl": "bl1"}


def openliga_fixture(row: Any, competition: str, season: str, url: str, now: datetime) -> Fixture:
    kickoff = datetime.fromisoformat(row["matchDateTimeUTC"])
    if kickoff.tzinfo is None or str(row["leagueSeason"]) != season[:4]:
        raise ProviderFault("invalid_openliga_scope")
    stage = None
    if competition == "uefa_el":
        round_number = row["group"]["groupOrderID"]
        if type(round_number) is not int or not 1 <= round_number <= 8:
            raise ProviderFault("unreviewed_uefa_stage")
        if row["leagueId"] != 6000:
            raise ProviderFault("unreviewed_uefa_competition")
        stage = f"League, {round_number}"
    final = row["matchIsFinished"] is True
    scores = {
        item["resultTypeKind"]: (item["pointsTeam1"], item["pointsTeam2"])
        for item in row["matchResults"]
    }
    regular = scores.get("After90Minutes")
    return Fixture(
        competition=competition,
        season=season,
        kickoff=kickoff,
        source_date=date.fromisoformat(row["matchDateTime"][:10]),
        home=team(row["team1"]["teamName"]),
        away=team(row["team2"]["teamName"]),
        stage=stage,
        status="finished" if final else "unknown",
        result=score(regular, scores.get("HalfTime"), regulation=regular) if final else None,
        source=SourceObservation(
            provider="openligadb", source_id=str(row["matchID"]), url=url, retrieved_at=now
        ),
    )


def charts_result(row: Any, competition: str, season: str, url: str, now: datetime) -> Fixture:
    if row["stage"] != "league":
        raise ProviderFault("unreviewed_charts_stage")
    kickoff = datetime.fromisoformat(row["kickoff_utc"]) if row.get("kickoff_utc") else None
    values = [int(value) for value in row["score"].split(":")]
    return Fixture(
        competition=competition,
        season=season,
        kickoff=kickoff,
        source_date=date.fromisoformat(row["date"]),
        home=team(row["homeTeam"]),
        away=team(row["awayTeam"]),
        status="finished",
        result=score(values, regulation=tuple(values)),
        source=SourceObservation(
            provider="football_charts", source_id=str(row["id"]), url=url, retrieved_at=now
        ),
    )


def charts_fixture(row: Any, competition: str, season: str, url: str, now: datetime) -> Fixture:
    day = date.fromisoformat(row["match_date"])
    kickoff = datetime.fromisoformat(f"{day}T{row['time']}+00:00") if row.get("time") else None
    return Fixture(
        competition=competition,
        season=season,
        kickoff=kickoff,
        source_date=day,
        home=team(row["home_team"]),
        away=team(row["away_team"]),
        status="scheduled" if row["status"] == "scheduled" else "unknown",
        source=SourceObservation(
            provider="football_charts", source_id=row["slug"], url=url, retrieved_at=now
        ),
    )


class KeylessFootballProvider(HTTPFootballProvider):
    async def fixtures(self, competition: Competition, season: str) -> list[Fixture]:
        if not competition.enabled or season not in {"2025-26", "2026-27"}:
            raise ProviderFault("unreviewed_source_scope")
        try:
            if self.id == "football_charts":
                code = CHARTS[competition.id]
                year = int(season[:4])
                raw, url = await self._get(
                    f"/api/v1/leagues/{code}/results/", {"season": f"{year}-{year + 1}"}
                )
                if raw["league"] != code or raw["season"] != f"{year}-{year + 1}":
                    raise ProviderFault("invalid_charts_scope")
                rows = raw["matches"]
                if raw["count"] != len(rows):
                    raise ProviderFault("incomplete_source_snapshot")
                normalize = charts_result
            else:
                code = OPENLIGA[competition.id]
                if competition.id == "uefa_el" and season != "2026-27":
                    raise ProviderFault("unreviewed_source_scope")
                rows, url = await self._get(f"/getmatchdata/{code}/{season[:4]}", {})
                if any(item["leagueShortcut"] != code for item in rows):
                    raise ProviderFault("invalid_openliga_scope")
                normalize = openliga_fixture
            if not isinstance(rows, list) or not 1 <= len(rows) <= 400:
                raise ProviderFault("invalid_source_snapshot")
            now = datetime.now(UTC)
            records = [normalize(row, competition.id, season, url, now) for row in rows]
            if self.id == "football_charts" and season == "2026-27":
                upcoming, fixture_url = await self._get(f"/api/v1/leagues/{code}/fixtures/", {})
                if upcoming["league"] != code or upcoming["count"] != len(upcoming["matches"]):
                    raise ProviderFault("invalid_charts_scope")
                if len(upcoming["matches"]) > 60:
                    raise ProviderFault("invalid_source_snapshot")
                records.extend(
                    charts_fixture(row, competition.id, season, fixture_url, now)
                    for row in upcoming["matches"]
                    if row["league"] == code and row["status"] == "scheduled"
                )
            return records
        except ProviderFault:
            raise
        except (KeyError, ValueError, TypeError, AttributeError):
            raise ProviderFault("invalid_source_payload") from None
