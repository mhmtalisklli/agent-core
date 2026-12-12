"""Reviewed sources for durable internal model training and inference."""

from dataclasses import dataclass
from urllib.parse import urlsplit

from agentcore.domains.football.contracts import Fixture, SourceObservation

OPEN_RIGHTS = "openfootball_cc0_v1"
PITCH_RIGHTS = "pitchapi_terms_2026_12_11"
EARLIER_PITCH_RIGHTS = "pitchapi_terms_2026_11_29"
OPENLIGA_RIGHTS = "openligadb_odbl_v1"
RIGHTS_VERSION = "durable-evidence-v3"


@dataclass(frozen=True)
class Permission:
    id: str
    license: str
    terms: str
    host: str
    path_prefixes: tuple[str, ...]


DURABLE = {
    "openfootball": Permission(
        OPEN_RIGHTS,
        "CC0-1.0",
        "https://github.com/openfootball/football.json",
        "raw.githubusercontent.com",
        (
            "/openfootball/football.json/",
            "/openfootball/champions-league/",
            "/openfootball/europe/",
            "/openfootball/deutschland/",
            "/openfootball/england/",
        ),
    ),
    "pitchapi": Permission(
        PITCH_RIGHTS,
        "PitchAPI terms of use",
        "https://pitchapi.dev/terms",
        "api.pitchapi.dev",
        ("/v1/leagues/", "/v1/matches/", "/v1/fixtures/", "/v1/date/"),
    ),
    "openligadb": Permission(
        OPENLIGA_RIGHTS,
        "ODbL-1.0",
        "https://openligadb.de/en/license",
        "api.openligadb.de",
        ("/getmatchdata/",),
    ),
}
LICENSES = {entry.id: entry.license for entry in DURABLE.values()} | {
    EARLIER_PITCH_RIGHTS: DURABLE["pitchapi"].license,
}


def permission(source: SourceObservation) -> Permission | None:
    rule = DURABLE.get(source.provider)
    if not rule:
        return None
    url = urlsplit(source.url)
    if (
        url.scheme != "https"
        or url.netloc != rule.host
        or not url.path.startswith(rule.path_prefixes)
    ):
        return None
    return rule


def field_rights(item: Fixture, field: str) -> Permission | None:
    explicit = item.field_sources.get(field)
    # Historical enrichers did not say which result or half came from the secondary
    # source. Missing field provenance on a mixed snapshot cannot transfer its license.
    if not explicit and item.corroboration is not None:
        return None
    return permission(explicit or item.source)
