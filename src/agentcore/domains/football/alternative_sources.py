"""Bounded private research through reviewed provider endpoints."""

import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic import JsonValue, TypeAdapter

from agentcore.domains.football.providers import HTTPFootballProvider, ProviderFault
from agentcore.domains.football.repositories import FootballRepository
from agentcore.domains.football.research.store import ResearchStore

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

PITCH_NAMES = {
    "eng_pl": ("Premier League", {"EN", "ENG", "GB", "GB-ENG"}),
    "tur_sl": ("Super Lig", {"TR", "TUR"}),
    "esp_ll": ("LaLiga", {"ES", "ESP"}),
    "deu_bl": ("Bundesliga", {"DE", "GER", "DEU"}),
    "ita_sa": ("Serie A", {"IT", "ITA"}),
    "fra_l1": ("Ligue 1", {"FR", "FRA"}),
    "nld_ed": ("Eredivisie", {"NL", "NED", "NLD"}),
    "prt_pl": ("Liga Portugal", {"PT", "POR", "PRT"}),
    "uefa_cl": ("Champions League", set()),
    "uefa_el": ("Europa League", set()),
}
SPORTSDB_IDS = {
    "eng_pl": 4328,
    "tur_sl": 4339,
    "esp_ll": 4335,
    "deu_bl": 4331,
    "ita_sa": 4332,
    "fra_l1": 4334,
    "nld_ed": 4337,
    "prt_pl": 4344,
    "uefa_cl": 4480,
    "uefa_el": 4481,
}
PITCH_DETAILS = ("stats", "players", "lineups", "events", "shots")
JSON_VALUE = TypeAdapter(JsonValue)


def pitch_season(season: str) -> str:
    return f"{season[:4]}/{int(season[:4]) + 1}"


def resolve_pitch(rows: list[Any], competition: str, season: str) -> str | None:
    name, countries = PITCH_NAMES[competition]
    reviewed_name = name.casefold()
    candidates = [
        row["id"]
        for row in rows
        if row["name"].casefold().replace("ü", "u") == reviewed_name
        and (not countries or row["country_code"].upper() in countries)
        and row.get("is_free") is True
        and isinstance(row.get("seasons"), list)
        and pitch_season(season) in row["seasons"]
        and re.fullmatch(r"l_[A-Za-z0-9]{6}", row["id"])
    ]
    return candidates[0] if len(candidates) == 1 else None


class PitchAPIProvider(HTTPFootballProvider):
    async def read(self, path: str, params: dict[str, str]) -> Any:
        self.quota.clear()
        body, _ = await self._get(path, params)
        if self.quota.get("x-quota-limit") != 15_000 or "x-quota-remaining" not in self.quota:
            raise ProviderFault("free_quota_unverified")
        if not isinstance(body, dict) or "error" in body or "data" not in body:
            raise ProviderFault("invalid_pitch_response")
        return body["data"]

    async def catalog(self, season: str) -> dict[str, str | None]:
        root = await self.read("/leagues", {})
        leagues = root.get("leagues") if isinstance(root, dict) else None
        if not isinstance(leagues, list) or not 1 <= len(leagues) <= 150:
            raise ProviderFault("invalid_pitch_catalog")
        try:
            return {key: resolve_pitch(leagues, key, season) for key in PITCH_NAMES}
        except (KeyError, TypeError, AttributeError):
            raise ProviderFault("invalid_pitch_catalog") from None

    async def sample(self, league: str, season: str) -> dict[str, JsonValue]:
        if not re.fullmatch(r"l_[A-Za-z0-9]{6}", league):
            raise ProviderFault("invalid_pitch_league")
        root = await self.read(
            f"/leagues/{league}/matches", {"season": pitch_season(season), "status": "all"}
        )
        reference = root.get("league") if isinstance(root, dict) else None
        rows = root.get("matches") if isinstance(root, dict) else None
        if (
            not isinstance(reference, dict)
            or reference.get("id") != league
            or reference.get("season") != pitch_season(season)
            or not isinstance(rows, list)
            or len(rows) > 800
        ):
            raise ProviderFault("invalid_pitch_season_scope")
        finished = [
            row
            for row in rows
            if isinstance(row, dict)
            and row.get("status") == "finished"
            and isinstance(row.get("time_utc"), str)
            and isinstance(row.get("id"), str)
            and re.fullmatch(r"m_[A-Za-z0-9]{6}", row["id"])
        ]
        result: dict[str, JsonValue] = {"fixtures": len(rows), "finished": len(finished)}
        if not finished:
            return result
        match = max(finished, key=lambda row: row["time_utc"])["id"]
        result["match"] = match
        details: dict[str, JsonValue] = {}
        for field in PITCH_DETAILS:
            try:
                data = await self.read(f"/matches/{match}/{field}", {})
            except ProviderFault as error:
                if str(error) != "http_404":
                    raise
                continue
            if data:
                details[field] = JSON_VALUE.validate_python(data)
        lineups = details.get("lineups")
        result["confirmed_starting_lineups"] = (
            sum(
                isinstance(side := lineups.get(name), dict)
                and side.get("confirmed") is True
                and isinstance(starters := side.get("starters"), list)
                and len(starters) == 11
                for name in ("home", "away")
            )
            if isinstance(lineups, dict)
            else None
        )
        shots = details.get("shots")
        periods = shots.get("periods") if isinstance(shots, dict) else None
        result["shots_with_xg"] = (
            sum(
                isinstance(shot, dict) and type(shot.get("expected_goals")) in (float, int)
                for period in periods
                if isinstance(period, dict) and isinstance(items := period.get("shots"), list)
                for shot in items
            )
            if isinstance(periods, list)
            else None
        )
        result["details"] = details
        return result


async def pitch_research(
    football: "FootballService",
    competition: str | None,
) -> dict[str, object]:
    adapter = PitchAPIProvider("pitchapi", football.repository, approved=True)
    leagues = await adapter.catalog(football.current)
    sample = None
    if competition:
        league = leagues.get(competition)
        if league is None:
            raise ProviderFault("pitch_competition_unverified")
        sample = await adapter.sample(league, football.current)
    now = datetime.now(UTC)
    with football.repository.sessions.begin() as db:
        ResearchStore.put(
            db,
            f"pitchapi:{now.isoformat()}",
            "pitchapi_research",
            {
                "catalog": {key: value for key, value in leagues.items()},
                "season": football.current,
                "competition": competition,
                "sample": sample,
                "quota": dict(adapter.quota),
                "source": "https://api.pitchapi.dev/v1",
            },
            now,
        )
    details = sample.get("details") if sample else None
    return {
        "season": football.current,
        "catalog": leagues,
        "sample": {key: value for key, value in sample.items() if key != "details"}
        if sample
        else None,
        "responded_with_data": sorted(details) if isinstance(details, dict) else [],
        "quota": adapter.quota,
    }


async def sportsdb_probe(repository: FootballRepository, season: str) -> dict[str, object]:
    """Development-only free V1 probes. Retain no feed content."""
    adapter = HTTPFootballProvider("thesportsdb", repository)
    source_season = pitch_season(season).replace("/", "-")
    coverage: dict[str, JsonValue] = {}
    candidate = None
    blocked = False
    for league, source_id in SPORTSDB_IDS.items():
        if blocked:
            coverage[league] = "not_attempted_after_quota"
            continue
        try:
            data, _ = await adapter._get(
                "/eventsseason.php", {"id": str(source_id), "s": source_season}
            )
        except ProviderFault as error:
            coverage[league] = str(error)
            blocked = str(error) in {"rate_limited", "daily_budget_exhausted"}
            continue
        events = data.get("events") if isinstance(data, dict) else None
        coverage[league] = (
            sum(
                row.get("idLeague") == str(source_id) and row.get("strSeason") == source_season
                for row in events
                if isinstance(row, dict)
            )
            if isinstance(events, list)
            else 0
        )
        if isinstance(events, list):
            candidate = candidate or next(
                (
                    row["idEvent"]
                    for row in events
                    if isinstance(row, dict)
                    and row.get("idLeague") == str(source_id)
                    and row.get("strSeason") == source_season
                    and row.get("intHomeScore") is not None
                    and isinstance(row.get("idEvent"), str)
                    and row["idEvent"].isdecimal()
                ),
                None,
            )
    detail: dict[str, JsonValue] = {}
    if candidate and not blocked:
        for path, key in (
            ("lookuplineup.php", "lineup"),
            ("lookuptimeline.php", "timeline"),
            ("lookupeventstats.php", "eventstats"),
        ):
            try:
                data, _ = await adapter._get(f"/{path}", {"id": candidate})
                rows = data.get(key) if isinstance(data, dict) else None
                detail[key] = len(rows) if isinstance(rows, list) else None
            except ProviderFault as error:
                detail[key] = str(error)
                if str(error) in {"rate_limited", "daily_budget_exhausted"}:
                    break
    now = datetime.now(UTC)
    with repository.sessions.begin() as db:
        ResearchStore.put(
            db,
            f"thesportsdb:{now.isoformat()}",
            "sportsdb_probe",
            {"season": season, "counts": coverage, "sample_counts": detail},
            now,
        )
    return {"season": season, "counts": coverage, "sample_counts": detail}
