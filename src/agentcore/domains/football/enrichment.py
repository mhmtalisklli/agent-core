"""Controlled joins between a public snapshot and authenticated fixture evidence."""

from datetime import UTC, datetime
from hashlib import sha256

from agentcore.contracts import Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.providers import HTTPFootballProvider
from agentcore.domains.football.reconciliation import reconcile
from agentcore.domains.football.research.store import ResearchStore
from agentcore.domains.football.services import FootballService

# Explicit source aliases verified against the domestic fixtures. Unmatched names stay unmatched.
FD_ALIASES = {
    ("football_data", "afc-bournemouth"): "afc-bournemouth",
    ("football_data", "manchester-city-fc"): "manchester-city-fc",
    ("football_data", "tottenham-hotspur-fc"): "tottenham-hotspur-fc",
}


async def enrich(
    football: FootballService, provider_name: str, competition: str
) -> dict[str, int | str]:
    provider = HTTPFootballProvider(provider_name, football.repository, approved=True)
    primary = football.records(competition=competition)
    remote = await provider.fixtures(football.enabled[competition], football.current)
    matches = {(row.home.id, row.away.id, row.stage): row for row in primary}
    enriched: list[Fixture] = []
    full = not primary
    conflicts = matched = unmapped = 0
    with football.repository.sessions.begin() as db:
        for row in remote:
            key = (
                FD_ALIASES.get((provider_name, row.home.id), row.home.id),
                FD_ALIASES.get((provider_name, row.away.id), row.away.id),
                row.stage,
            )
            reference = matches.get(key)
            if reference is None:
                unmapped += not full
                continue
            decision = reconcile(reference, row, FD_ALIASES)
            evidence: Payload = {
                "decision": decision.model_dump(mode="json"),
                "source": row.source.model_dump(mode="json"),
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
