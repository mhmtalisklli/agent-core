"""Conservative matching of the StatPal league and season catalog."""

import re
import unicodedata
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from pydantic import AwareDatetime, Field
from sqlalchemy.orm import Session

from agentcore.contracts import Contract
from agentcore.domains.football.providers import ProviderFault
from agentcore.domains.football.research.store import ResearchStore
from agentcore.domains.football.statpal_access import StatPalClient

# Country and tier are part of the match. Reserve youth, women's leagues and similar cups.
TARGETS: dict[str, tuple[set[str], set[str]]] = {
    "tur_sl": ({"turkey", "turkiye"}, {"super lig", "super league", "trendyol super lig"}),
    "eng_pl": ({"england"}, {"premier league"}),
    "esp_ll": ({"spain"}, {"la liga", "laliga", "primera", "primera division", "laliga ea sports"}),
    "deu_bl": ({"germany"}, {"bundesliga", "1 bundesliga"}),
    "ita_sa": ({"italy"}, {"serie a"}),
    "fra_l1": ({"france"}, {"ligue 1"}),
    "nld_ed": ({"netherlands", "holland"}, {"eredivisie"}),
    "prt_pl": (
        {"portugal"},
        {"primeira liga", "liga portugal", "liga portugal betclic", "portuguese liga"},
    ),
    "uefa_cl": ({"europe"}, {"champions league", "uefa champions league"}),
    "uefa_el": ({"europe"}, {"europa league", "uefa europa league"}),
}
CATALOG_KIND = "statpal_catalog"


def words(value: object) -> str:
    if not isinstance(value, str):
        return ""
    plain = unicodedata.normalize("NFKD", value.casefold()).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", plain))


def items(value: object) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        return [value]
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def dictionary(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def native_id(value: object) -> str | None:
    if type(value) is int:
        value = str(value)
    return value if isinstance(value, str) and re.fullmatch(r"[0-9]{1,16}", value) else None


def provider_season(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    season = value.replace("/", "-").strip()
    return season if re.fullmatch(r"(?:19|20)\d{2}(?:-(?:19|20)\d{2})?", season) else None


def season_list(value: object) -> tuple[str, ...]:
    rows = items(dictionary(value).get("season"))
    return tuple(
        sorted({s for item in rows if (s := provider_season(item.get("name")))}, reverse=True)
    )


class League(Contract):
    competition: str
    statpal_id: str = Field(pattern=r"^[0-9]{1,16}$")
    active_season: str | None
    matches: tuple[str, ...]
    standings: tuple[str, ...]


class Catalog(Contract):
    checked_at: AwareDatetime
    leagues: tuple[League, ...]
    unresolved: tuple[str, ...]


def identify(
    league_payload: dict[str, Any],
    season_payload: dict[str, Any],
    enabled: Iterable[str],
    now: datetime,
) -> Catalog:
    leagues = items(dictionary(league_payload.get("leagues")).get("league"))
    season_rows = items(dictionary(season_payload.get("seasons")).get("league"))
    if not leagues or not season_rows:
        raise ProviderFault("statpal_catalog_shape")
    history = {native_id(row.get("id")): row for row in season_rows}
    resolved, unresolved = [], []
    for competition in sorted(set(enabled)):
        countries, names = TARGETS.get(competition, (set(), set()))
        matches = {
            identifier: row
            for row in leagues
            if (identifier := native_id(row.get("id")))
            and words(row.get("country")) in countries
            and words(row.get("name")) in names
        }
        if len(matches) != 1:
            unresolved.append(competition)
            continue
        provider_id, row = next(iter(matches.items()))
        archived = history.get(provider_id, {})
        resolved.append(
            League(
                competition=competition,
                statpal_id=provider_id,
                active_season=provider_season(row.get("season")),
                matches=season_list(archived.get("matches")),
                standings=season_list(archived.get("standings")),
            )
        )
    return Catalog(checked_at=now, leagues=tuple(resolved), unresolved=tuple(unresolved))


def discover(client: StatPalClient, enabled: Iterable[str], *, probe: bool) -> Catalog:
    leagues = client.fetch("leagues", {}, probe=probe)
    seasons = client.fetch("seasons", {}, probe=probe)
    now = datetime.now(UTC)
    result = identify(leagues, seasons, enabled, now)
    with client.sessions.begin() as db:
        ResearchStore.put(
            db,
            f"statpal-catalog:{now.isoformat()}",
            CATALOG_KIND,
            result.model_dump(mode="json"),
            now,
        )
    return result


def latest_catalog(db: Session) -> Catalog | None:
    from sqlalchemy import select

    from agentcore.domains.football.research.store import ResearchRow

    row = db.scalar(
        select(ResearchRow)
        .where(ResearchRow.kind == CATALOG_KIND)
        .order_by(ResearchRow.created_at.desc())
        .limit(1)
    )
    return Catalog.model_validate(row.data) if row else None
