"""Controlled joins between a public snapshot and authenticated fixture evidence."""

from datetime import UTC, datetime
from hashlib import sha256

from agentcore.contracts import Payload
from agentcore.domains.football.additional import KeylessFootballProvider
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.providers import HTTPFootballProvider, ProviderFault
from agentcore.domains.football.reconciliation import reconcile
from agentcore.domains.football.research.store import ResearchStore
from agentcore.domains.football.services import FootballService

# Explicit source aliases verified against the domestic fixtures. Unmatched names stay unmatched.
ALIASES = {
    ("football_data", "vitória-sc"): "vitória-guimarães",
    ("openligadb", "tsg-hoffenheim"): "tsg-1899-hoffenheim",
    **{
        ("football_charts", a): b
        for a, b in {
            "besiktas": "beşiktaş",
            "erzurumspor": "bb-erzurumspor",
            "gaziantep": "gaziantep-fk",
            "eyupspor": "eyüpspor",
            "amedspor": "amed",
            "fenerbahce": "fenerbahçe",
            "corum": "çorum",
            "goztepe": "göztepe",
            "alanyaspor": "aytemiz-alanyaspor",
            "konyaspor": "atiker-konyaspor",
            "rizespor": "çaykur-rizespor",
            "basaksehir": "i-stanbul-başakşehir",
            "genclerbirligi": "gençlerbirligi",
        }.items()
    },
    ("football_data", "afc-bournemouth"): "afc-bournemouth",
    ("football_data", "manchester-city-fc"): "manchester-city-fc",
    ("football_data", "tottenham-hotspur-fc"): "tottenham-hotspur-fc",
}


async def enrich(
    football: FootballService, provider_name: str, competition: str, season: str | None = None
) -> dict[str, int | str]:
    if provider_name == "api_football":
        raise ProviderFault("provider_disabled")
    provider_type = (
        KeylessFootballProvider
        if provider_name in {"football_charts", "openligadb"}
        else HTTPFootballProvider
    )
    provider = provider_type(provider_name, football.repository, approved=True)
    season = season or football.current
    primary = football.records(season, competition)
    remote = await provider.fixtures(football.enabled[competition], season)
    at = datetime.now(UTC)
    with football.repository.sessions.begin() as db:
        ResearchStore.put(
            db,
            f"fixture-source:{provider_name}:{competition}:{season}:{at.isoformat()}",
            "source_fixtures",
            {
                "competition": competition,
                "season": season,
                "provider": provider_name,
                "fixtures": [fixture.model_dump(mode="json") for fixture in remote],
            },
            at,
        )
    if season != football.current:
        return {
            "provider": provider_name,
            "competition": competition,
            "fetched": len(remote),
            "utc_kickoffs": sum(row.kickoff is not None for row in remote),
        }
    aliases = ALIASES if not competition.startswith("uefa_") else {}
    matches = {(row.home.id, row.away.id, row.stage): row for row in primary}
    enriched: list[Fixture] = []
    full = not primary
    conflicts = matched = unmapped = 0
    with football.repository.sessions.begin() as db:
        for row in remote:
            key = (
                aliases.get((provider_name, row.home.id), row.home.id),
                aliases.get((provider_name, row.away.id), row.away.id),
                row.stage,
            )
            reference = matches.get(key)
            if reference is None:
                unmapped += not full
                if not full:
                    ResearchStore.put(
                        db,
                        f"unmapped:{sha256(row.model_dump_json().encode()).hexdigest()}",
                        "reconciliation",
                        {
                            "decision": {"state": "unmapped"},
                            "source": row.source.model_dump(mode="json"),
                            "competition": competition,
                        },
                        row.source.retrieved_at,
                    )
                continue
            decision = reconcile(reference, row, aliases)
            evidence: Payload = {
                "decision": decision.model_dump(mode="json"),
                "source": row.source.model_dump(mode="json"),
                "competition": competition,
            }
            digest = sha256(decision.model_dump_json().encode() + row.model_dump_json().encode())
            ResearchStore.put(
                db,
                f"reconciliation:{digest.hexdigest()}",
                "reconciliation",
                evidence,
                datetime.now(UTC),
            )
            if decision.state == "conflict":
                conflicts += 1
                continue
            if decision.state != "match":
                unmapped += 1
                continue
            matched += 1
            if (row.source.provider, row.source.source_id) == (
                reference.source.provider,
                reference.source.source_id,
            ):
                enriched.append(row)
                continue
            enriched.append(
                reference.model_copy(
                    update={
                        "corroboration": row.source,
                        "kickoff": row.kickoff or reference.kickoff,
                        "source_date": row.source_date if row.kickoff else reference.source_date,
                        "result": reference.result or row.result,
                        "status": "finished" if reference.result else row.status,
                    }
                )
            )
    imported, revised, unchanged = football.repository.ingest(remote if full else enriched)
    return {
        "provider": provider_name,
        "competition": competition,
        "fetched": len(remote),
        "finished": sum(item.result is not None for item in remote),
        "utc_kickoffs": sum(row.kickoff is not None for row in remote),
        "matched": matched,
        "conflicts": conflicts,
        "unmapped": unmapped,
        "inserted": imported,
        "revised": revised,
        "unchanged": unchanged,
    }
