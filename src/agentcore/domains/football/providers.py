import asyncio
import re
import unicodedata
from datetime import UTC, date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import httpx

from agentcore.domains.football.contracts import (
    Competition,
    Fixture,
    MatchResult,
    SourceObservation,
    Team,
)
from agentcore.security.secret_files import read_private_key


class Capability(StrEnum):
    COMPETITIONS = "competitions"
    SEASONS = "seasons"
    TEAMS = "teams"
    FIXTURES = "fixtures"
    RESULTS = "results"
    STANDINGS = "standings"
    STATISTICS = "statistics"
    SQUADS = "squads"
    AVAILABILITY = "availability"
    HISTORY = "history"
    NEWS = "news"


class ProviderFault(ValueError):
    pass


class Budget(Protocol):
    def reserve(self, provider: str) -> None: ...


class FootballProvider(Protocol):
    id: str
    capabilities: frozenset[Capability]

    async def fixtures(self, competition: Competition, season: str) -> list[Fixture]: ...


ROOTS = {
    "openfootball": "https://raw.githubusercontent.com/openfootball/football.json",
    "football_data": "https://api.football-data.org",
    "api_football": "https://v3.football.api-sports.io",
    "pitchapi": "https://api.pitchapi.dev/v1",
    "thesportsdb": "https://www.thesportsdb.com/api/v1/json/123",
    "openligadb": "https://api.openligadb.de",
    "football_charts": "https://api.football-charts.com",
    "api_ninjas": "https://api.api-ninjas.com",
}
MAX_BYTES = 1_500_000
MAX_ROWS = 800
BASE_CAPABILITIES = frozenset(
    {
        Capability.COMPETITIONS,
        Capability.SEASONS,
        Capability.TEAMS,
        Capability.FIXTURES,
        Capability.RESULTS,
        Capability.HISTORY,
    }
)


def team(name: str) -> Team:
    normalized = unicodedata.normalize("NFKC", name).strip()
    if not normalized or len(normalized) > 100 or any(ord(ch) < 32 for ch in normalized):
        raise ProviderFault("invalid_team")
    identity = re.sub(r"\W+", "-", normalized.casefold()).strip("-")
    if not identity:
        raise ProviderFault("invalid_team")
    return Team(id=identity, name=normalized)


def score(values: Any, half: Any = None, **details: Any) -> MatchResult | None:
    if values is None or values == [None, None]:
        return None
    if not isinstance(values, list | tuple) or len(values) != 2:
        raise ProviderFault("invalid_score")
    return MatchResult(home=values[0], away=values[1], half_time=half, **details)


def score_pair(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, dict):
        return None
    home, away = value.get("home"), value.get("away")
    return (home, away) if type(home) is int and type(away) is int else None


class HTTPFootballProvider:
    capabilities = BASE_CAPABILITIES

    def __init__(
        self,
        provider: str,
        budget: Budget,
        *,
        approved: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.id, self.budget, self.approved, self.transport = provider, budget, approved, transport
        self.quota: dict[str, int] = {}

    async def _get(
        self, path: str, params: dict[str, str], *, as_text: bool = False
    ) -> tuple[Any, str]:
        headers = {"User-Agent": "AgentCore (+https://github.com/mhmtalisklli/agent-core)"}
        if self.id not in {"openfootball", "openligadb", "football_charts", "thesportsdb"}:
            if self.id == "api_ninjas":
                raise ProviderFault("provider_storage_prohibited")
            if not self.approved:
                raise ProviderFault("free_account_not_approved")
            try:
                key = read_private_key(Path(".agentcore/football-keys") / self.id)
            except ValueError:
                raise ProviderFault("credentials_unavailable") from None
            auth_header = {"football_data": "X-Auth-Token", "pitchapi": "X-API-KEY"}
            headers[auth_header.get(self.id, "x-apisports-key")] = key.get_secret_value()
        async with httpx.AsyncClient(
            trust_env=False,
            follow_redirects=False,
            timeout=8,
            transport=self.transport,
            headers=headers,
        ) as client:
            for attempt in range(1 if self.id == "openligadb" else 2):
                self.budget.reserve(self.id)
                try:
                    async with client.stream(
                        "GET",
                        (
                            "https://raw.githubusercontent.com/openfootball"
                            if as_text
                            else ROOTS[self.id]
                        )
                        + path,
                        params=params,
                    ) as result:
                        for label in (
                            "x-requests-available-minute",
                            "x-ratelimit-requests-remaining",
                            "x-quota-limit",
                            "x-quota-remaining",
                        ):
                            header = result.headers.get(label, "")
                            if header.isdecimal() and len(header) <= 6:
                                self.quota[label] = int(header)
                        if result.status_code == 429:
                            raise ProviderFault("rate_limited")
                        if result.status_code in {401, 403}:
                            raise ProviderFault("authorization_or_coverage")
                        if result.status_code >= 500 and attempt == 0 and self.id != "openligadb":
                            await asyncio.sleep(0.3)
                            continue
                        if result.status_code != 200:
                            raise ProviderFault(f"http_{result.status_code}")
                        raw = bytearray()
                        async for chunk in result.aiter_bytes():
                            raw.extend(chunk)
                            if len(raw) > MAX_BYTES:
                                raise ProviderFault("response_limit")
                        import json

                        return raw.decode() if as_text else json.loads(raw), str(result.url)
                except httpx.TransportError:
                    if attempt == 0:
                        await asyncio.sleep(0.3)
                    else:
                        raise ProviderFault("transport_unavailable") from None
                except (TypeError, ValueError) as error:
                    if isinstance(error, ProviderFault):
                        raise
                    raise ProviderFault("invalid_payload") from None
        raise ProviderFault("transport_unavailable")

    async def fixtures(self, competition: Competition, season: str) -> list[Fixture]:
        if competition.enabled and self.id == "openfootball":
            if not re.fullmatch(r"20\d{2}-\d{2}", season):
                raise ProviderFault("invalid_season")
            path = {
                ("tur_sl", "2026-27"): "/europe/master/turkey/2026-27_tr1.txt",
                ("uefa_cl", "2024-25"): "/champions-league/master/2024-25/cl.txt",
                ("uefa_cl", "2025-26"): "/champions-league/master/2025-26/cl.txt",
                ("uefa_el", "2025-26"): "/champions-league/master/2025-26/elq.txt",
                ("uefa_el", "2024-25"): "/champions-league/master/2024-25/el.txt",
            }.get((competition.id, season))
            if path:
                from agentcore.domains.football.open_text import parse_text

                raw, url = await self._get(path, {}, as_text=True)
                return parse_text(raw, competition, season, url, datetime.now(UTC))
        code = competition.sources.get(self.id)
        if not competition.enabled or not code or not re.fullmatch(r"20\d{2}-\d{2}", season):
            raise ProviderFault("coverage_unavailable")
        if not re.fullmatch(r"[A-Za-z0-9.]{1,10}", code):
            raise ProviderFault("invalid_competition_mapping")
        if self.id == "openfootball":
            path, params, key = f"/master/{season}/{code}.json", {}, "matches"
        elif self.id == "football_data":
            path, params, key = (
                f"/v4/competitions/{code}/matches",
                {"season": season[:4]},
                "matches",
            )
        else:
            await self.verify_free()
            path, params, key = "/fixtures", {"league": code, "season": season[:4]}, "response"
        raw, url = await self._get(path, params)
        if not isinstance(raw, dict) or raw.get("errors"):
            raise ProviderFault("upstream_access_or_coverage")
        rows = raw.get(key)
        if (
            not isinstance(rows, list)
            or not 1 <= len(rows) <= MAX_ROWS
            or raw.get("paging", {}).get("total", 1) != 1
        ):
            raise ProviderFault("invalid_or_incomplete_snapshot")
        now = datetime.now(UTC)
        try:
            return [self.normalize(row, competition, season, url, now) for row in rows]
        except (KeyError, ValueError, TypeError, AttributeError):
            raise ProviderFault("invalid_fixture_payload") from None

    async def verify_free(self) -> None:
        if self.id != "api_football":
            raise ProviderFault("unsupported_account_verification")
        status, _ = await self._get("/status", {})
        account = status.get("response") if isinstance(status, dict) else None
        subscription = account.get("subscription") if isinstance(account, dict) else None
        if (
            not isinstance(subscription, dict)
            or str(subscription.get("plan")).lower() != "free"
            or subscription.get("active") is False
        ):
            raise ProviderFault("free_account_unverified")

    async def league_coverage(self, competition: Competition, season: str) -> dict[str, object]:
        code = competition.sources.get("api_football", "")
        if (
            not competition.enabled
            or not code.isdecimal()
            or not re.fullmatch(r"20\d{2}-\d{2}", season)
        ):
            raise ProviderFault("coverage_unavailable")
        await self.verify_free()
        payload, _ = await self._get("/leagues", {"id": code, "season": season[:4]})
        if not isinstance(payload, dict) or payload.get("errors"):
            raise ProviderFault("upstream_access_or_coverage")
        rows = payload.get("response")
        if not isinstance(rows, list) or len(rows) != 1:
            raise ProviderFault("season_unavailable")
        matches = [row for row in rows[0].get("seasons", []) if str(row.get("year")) == season[:4]]
        if str(rows[0].get("league", {}).get("id")) != code or len(matches) != 1:
            raise ProviderFault("season_unavailable")
        coverage = matches[0].get("coverage")
        if not isinstance(coverage, dict):
            raise ProviderFault("coverage_unavailable")
        fields = {
            key: value
            for key, value in coverage.items()
            if key
            in {
                "fixtures",
                "standings",
                "players",
                "injuries",
                "top_scorers",
                "top_assists",
            }
        }
        return {
            "competition": competition.id,
            "season": season,
            "coverage": fields,
            "quota": self.quota,
        }

    def normalize(
        self, row: Any, competition: Competition, season: str, url: str, now: datetime
    ) -> Fixture:
        kickoff = None
        status = "unknown"
        match = None
        published = None
        stage = None
        if self.id == "openfootball":
            home, away = team(row["team1"]), team(row["team2"])
            source_id = f"{home.id}:{away.id}"
            day = date.fromisoformat(row["date"])
            values = row.get("score") or {}
            match = (
                score(values.get("ft"), values.get("ht"))
                if isinstance(values, dict)
                else score(values)
            )
            status = "finished" if match else "listed"
        elif self.id == "football_data":
            home, away = team(row["homeTeam"]["name"]), team(row["awayTeam"]["name"])
            source_id = str(row["id"])
            stage = row.get("stage") if competition.id.startswith("uefa_") else None
            kickoff = datetime.fromisoformat(row["utcDate"])
            day = kickoff.date()
            status = {
                "FINISHED": "finished",
                "SCHEDULED": "scheduled",
                "TIMED": "scheduled",
                "POSTPONED": "postponed",
                "CANCELLED": "cancelled",
                "ABANDONED": "abandoned",
            }.get(row["status"], "unknown")
            if status == "finished":
                figures = row["score"]
                full = score_pair(figures.get("fullTime"))
                regular = score_pair(figures.get("regularTime"))
                if figures.get("duration") == "REGULAR":
                    regular = full
                match = score(
                    full,
                    score_pair(figures.get("halfTime")),
                    regulation=regular,
                    extra_time=score_pair(figures.get("extraTime")),
                    penalties=score_pair(figures.get("penalties")),
                )
            if row.get("lastUpdated"):
                published = datetime.fromisoformat(row["lastUpdated"])
        else:
            fixture = row["fixture"]
            home, away = team(row["teams"]["home"]["name"]), team(row["teams"]["away"]["name"])
            source_id = str(fixture["id"])
            stage = (
                row.get("league", {}).get("round") if competition.id.startswith("uefa_") else None
            )
            kickoff = datetime.fromisoformat(fixture["date"])
            day = kickoff.date()
            status = {
                "FT": "finished",
                "AET": "finished",
                "PEN": "finished",
                "ABD": "abandoned",
                "NS": "scheduled",
                "PST": "postponed",
                "CANC": "cancelled",
            }.get(fixture["status"]["short"], "unknown")
            if status == "finished":
                goals = score_pair(row["goals"])
                figures = row.get("score", {})
                match = score(
                    goals,
                    score_pair(figures.get("halftime")),
                    regulation=score_pair(figures.get("fulltime"))
                    or (goals if fixture["status"]["short"] == "FT" else None),
                    extra_time=score_pair(figures.get("extratime")),
                    penalties=score_pair(figures.get("penalty")),
                )
        return Fixture.model_validate(
            {
                "competition": competition.id,
                "season": season,
                "home": home,
                "away": away,
                "source_date": day,
                "kickoff": kickoff,
                "status": status,
                "stage": stage,
                "result": match,
                "source": SourceObservation(
                    provider=self.id,
                    source_id=source_id,
                    url=url,
                    retrieved_at=now,
                    published_at=published,
                ),
            }
        )


class MockFootballProvider:
    id = "mock"
    capabilities = BASE_CAPABILITIES

    def __init__(self, records: list[Fixture]) -> None:
        self.records = records

    async def fixtures(self, competition: Competition, season: str) -> list[Fixture]:
        return [
            item
            for item in self.records
            if item.competition == competition.id and item.season == season
        ]
