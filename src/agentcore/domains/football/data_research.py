"""Source catalog health and immutable coverage snapshots for private research."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import TYPE_CHECKING

from agentcore.contracts import AgentContext, Contract
from agentcore.domains.football.contracts import Fixture, FootballInput, IngestionReport
from agentcore.domains.football.pitch_bulk import coverage as pitch_coverage
from agentcore.domains.football.providers import HTTPFootballProvider, ProviderFault
from agentcore.domains.football.research.store import ResearchStore
from agentcore.domains.football.statpal_catalog import latest_catalog
from agentcore.domains.football.supplemental import SquadSnapshot

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService


REVIEWED = {
    "openfootball": "CC0 · yerel maç arşivi",
    "football_data": "Mevcut ücretsiz hesap · yerel kayıt, ham veri paylaşılmaz",
    "openligadb": "ODbL 1.0 · OpenLigaDB atfıyla · kullanıcı katkılı",
    "football_charts": "Data by football-charts.com · kişisel araştırma · 25/gün anahtarsız",
    "api_football": "Doğrudan adaptör korunuyor · veri alımı kapalı",
    "api_football_rapidapi": "Resmî dağıtım · kesin sıfır ücret doğrulanmadı · kapalı",
    "pitchapi": "15.000/gün · yerel araştırma · doğrulanmış ücretsiz hesap",
    "statpal": "Deneme hesabı · saklama ve eğitim izinleri hesaba özel doğrulanır",
    "sportapi7": "Ayrı RapidAPI ürünü · upstream saklama izni ve ücret güvencesi yok · kapalı",
    "sportmonks": "Ücretsiz plan Danimarka ve İskoçya · hedef lig kapsamı yok",
    "thesportsdb": "V1 paylaşımlı test erişimi · 30/dk · düzenli veri alımı kapalı",
    "api_ninjas": "3.000/ay, 100/saat · ücretsiz planda saklama yasak",
    "statsbomb": "Araştırma lisansı · atıf ve logo · izin kapsamı incelemede",
    "wyscout": "Figshare olay arşivi CC BY 4.0 · beş yerel lig, 2017/18",
    "impect": "Atıflı araştırma lisansı · Bundesliga 2023/24",
    "official_news": "TFF/UEFA/kulüp duyuruları için izinli otomatik besleme doğrulanmadı",
    "third_party_news": "Transfermarkt/Sofascore/FotMob/Understat · otomasyon izni doğrulanmadı",
}
OPTIONAL = (
    "squads",
    "players",
    "lineups",
    "injuries",
    "suspensions",
    "statistics",
    "xg",
    "news",
)


class Coverage(Contract):
    competition: str
    season: str
    provider: str
    observed: int
    expected: int | None
    results: int
    missing_completed: int
    past_without_result: int
    utc: int
    teams: int
    conflicts: int = 0
    fields: dict[str, int | None]
    retrieved_at: datetime | None
    quality: str


def measure(
    key: str,
    season: str,
    provider: str,
    rows: list[Fixture],
    now: datetime,
    *,
    expected: int | None = None,
) -> Coverage:
    timestamps = [
        source.retrieved_at
        for row in rows
        for source in (row.source, row.corroboration)
        if source and (provider == "canonical" or source.provider == provider)
    ]
    latest = max(timestamps, default=None)
    fields: dict[str, int | None] = dict.fromkeys(OPTIONAL)
    match_stats = [row.statistics for row in rows if row.statistics is not None]
    if match_stats:
        fields["statistics"] = len(match_stats)
        fields["xg"] = sum(item.xg is not None for item in match_stats) or None
    return Coverage(
        competition=key,
        season=season,
        provider=provider,
        observed=len(rows),
        expected=expected,
        results=sum(row.result is not None for row in rows),
        missing_completed=sum(row.status == "finished" and row.result is None for row in rows),
        past_without_result=sum(
            row.source_date < now.date() and row.result is None for row in rows
        ),
        utc=sum(row.kickoff is not None for row in rows),
        teams=len({team.id for row in rows for team in (row.home, row.away)}),
        fields=fields,
        retrieved_at=latest,
        quality="unavailable"
        if not latest
        else "stale"
        if now - latest > timedelta(days=3)
        else "observed",
    )


class CatalogObservation(Contract):
    status: str
    catalog: list[str]


class SourceMonitor(Contract):
    catalogs: dict[str, CatalogObservation]
    quotas: dict[str, dict[str, int]]
    requests: dict[str, int]
    licenses: dict[str, str]
    lines: list[str]


class DataReport(IngestionReport):
    fingerprint: str


class DataResearch:
    def __init__(self, football: "FootballService") -> None:
        self.football = football
        self.store = ResearchStore(football.repository.sessions)

    async def discover(self, provider: str, path: str) -> tuple[str, list[str], dict[str, int]]:
        adapter = HTTPFootballProvider(provider, self.football.repository)
        try:
            payload, _ = await adapter._get(path, {})
            if provider == "football_charts":
                rows = payload["leagues"]
                entries = {
                    f"{item['league']}:{season}" for item in rows for season in item["seasons"]
                }
            else:
                entries = {
                    f"{item['leagueShortcut']}:{item['leagueSeason']}"
                    for item in payload
                    if item["sport"]["sportId"] == 1
                }
            if not 1 <= len(entries) <= 1500:
                raise ProviderFault("invalid_catalog_size")
            return "verified", sorted(entries), adapter.quota
        except ProviderFault as error:
            reason = str(error)
            if reason in {"daily_budget_exhausted", "rate_limited"}:
                return reason, [], adapter.quota
        except (KeyError, TypeError, AttributeError):
            pass
        return "unavailable", [], adapter.quota

    async def run(self, context: AgentContext, data: FootballInput) -> DataReport:
        context.require("football:data-research")
        f = self.football
        now = datetime.now(UTC)
        catalogs = ["openligadb", "football_charts"]
        discovered = list(
            await asyncio.gather(
                self.discover("openligadb", "/getavailableleagues"),
                self.discover("football_charts", "/api/v1/leagues/"),
            )
        )
        pitch = self.store.latest("pitchapi_research")
        pitch_matrix = pitch_coverage(f) if pitch else None
        previous = self.store.latest("source_monitor")
        old = previous[0].get("catalogs") if previous else None
        stable = {
            key: CatalogObservation(status=status, catalog=entries)
            for key, (status, entries, _) in zip(catalogs, discovered, strict=True)
        }
        with f.repository.sessions() as db:
            statpal = latest_catalog(db)
        if statpal:
            stable["statpal"] = CatalogObservation(
                status="catalog_observed",
                catalog=[
                    f"{row.competition}:{season}"
                    for row in statpal.leagues
                    for season in row.matches
                ],
            )
        for provider, observation in stable.items():
            if observation.status not in {"daily_budget_exhausted", "rate_limited"}:
                continue
            prior = old.get(provider) if isinstance(old, dict) else None
            if isinstance(prior, dict):
                prior_catalog = prior.get("catalog")
                if isinstance(prior_catalog, list):
                    stable[provider] = observation.model_copy(update={"catalog": prior_catalog})
        squad_rows = self.store.latest("squad_snapshot", limit=100)
        squads_by_scope: dict[tuple[str, str], SquadSnapshot] = {}
        for payload in squad_rows:
            squad_sample = SquadSnapshot.model_validate(payload)
            squads_by_scope.setdefault(
                (squad_sample.competition, squad_sample.season), squad_sample
            )
        snapshots = self.store.latest("source_fixtures", limit=100)
        by_scope: dict[tuple[str, str, str], list[Fixture]] = {}
        for snapshot in snapshots:
            scope = (
                str(snapshot["competition"]),
                str(snapshot["season"]),
                str(snapshot["provider"]),
            )
            if scope not in by_scope:
                raw = snapshot["fixtures"]
                assert isinstance(raw, list)
                by_scope[scope] = [Fixture.model_validate(row) for row in raw]
        latest_archives = self.store.latest("archive_manifest", limit=30)
        current = []
        matrix = []
        for key in f.enabled:
            for season in sorted(f.archive_seasons | {f.current}):
                rows = f.repository.fixtures(key, season)
                expected: int | None = (
                    18 * 17
                    if key in {"deu_bl", "fra_l1", "nld_ed", "prt_pl", "tur_sl"}
                    else 20 * 19
                )
                if season != f.current or key.startswith("uefa_"):
                    expected = None
                canonical = measure(key, season, "canonical", rows, now, expected=expected)
                if squad := squads_by_scope.get((key, season)):
                    canonical.fields["squads"] = sum(
                        item.players is not None for item in squad.squads
                    )
                    canonical.fields["players"] = len(
                        {p.id for item in squad.squads for p in item.players or []}
                    )
                matrix.append(canonical)
                if season == f.current:
                    current.append(canonical)
                providers = {row.source.provider for row in rows}
                providers.update(p for c, s, p in by_scope if (c, s) == (key, season))
                if squad:
                    providers.add("football_data")
                for provider in sorted(providers):
                    source_rows = by_scope.get((key, season, provider))
                    if source_rows is None:
                        source_rows = [row for row in rows if row.source.provider == provider]
                    coverage = measure(key, season, provider, source_rows, now)
                    if provider == "football_data" and squad:
                        retrieved_at = max(
                            squad.squads[0].source.retrieved_at,
                            coverage.retrieved_at or squad.squads[0].source.retrieved_at,
                        )
                        coverage = coverage.model_copy(
                            update={
                                "fields": {
                                    **coverage.fields,
                                    **{
                                        field: canonical.fields[field]
                                        for field in ("squads", "players")
                                    },
                                },
                                "retrieved_at": retrieved_at,
                                "quality": "stale"
                                if now - retrieved_at > timedelta(days=3)
                                else "observed",
                            }
                        )
                    matrix.append(coverage)
        for archive in latest_archives:
            matrix.append(
                Coverage(
                    competition=str(archive["competition"]),
                    season=str(archive["season"]),
                    provider="wyscout",
                    observed=int(str(archive["matches"])),
                    expected=None,
                    results=0,
                    missing_completed=0,
                    past_without_result=0,
                    utc=0,
                    teams=0,
                    fields={**dict.fromkeys(OPTIONAL), "statistics": int(str(archive["matches"]))},
                    retrieved_at=datetime.fromisoformat(str(archive["retrieved_at"])),
                    quality="archive",
                )
            )
        recommendations = []
        for key, result in stable.items():
            before = old.get(key, {}) if isinstance(old, dict) else {}
            if (
                result.status not in {"daily_budget_exhausted", "rate_limited"}
                and result.model_dump(mode="json") != before
            ):
                recommendations.append(
                    f"{key} erişim/katalog değişikliği · önce kaynak kapsamını inceleyin."
                )
        stamp = now.isoformat()
        sportsdb = self.store.latest("sportsdb_probe")
        alternatives = [
            "API-Football ve RapidAPI kapalı · Sportmonks ücretsiz kapsamı hedef dışı.",
            (
                "PitchAPI: kimlik doğrulamalı katalog kaydedildi."
                if pitch
                else "PitchAPI: doğrulanmış ücretsiz hesap sonucu bekleniyor."
            ),
            (
                "TheSportsDB: ücretsiz test ölçümü kaydedildi."
                if sportsdb
                else "TheSportsDB: ücretsiz test ölçümü henüz yok."
            ),
        ]
        if pitch_matrix:
            alternatives.append(
                f"PitchAPI · {len(pitch_matrix['scopes'])} lig/sezon · "
                f"{pitch_matrix['detail_records']} ayrıntı gözlemi"
            )
        if statpal:
            alternatives.append(
                f"StatPal · {len(statpal.leagues)} organizasyon için sezon kataloğu görüldü."
            )
        lines = [
            "Futbol veri kaynakları · " + stamp,
            *[
                f"{row.competition} · {row.observed} maç · {row.results} sonuç · "
                f"{row.utc} UTC · saati eksik {row.observed - row.utc}"
                + (
                    f" · {row.fields['squads']} kadro / {row.fields['players']} oyuncu"
                    if row.fields["squads"] is not None
                    else ""
                )
                for row in current
            ],
            "Kaynaklar · "
            + " · ".join(
                f"{key}: {value[0]}" for key, value in zip(catalogs, discovered, strict=True)
            ),
            *recommendations,
            *alternatives,
            "Avrupa Ligi: OpenLigaDB verisi kullanıcı katkılıdır.",
            "Data by football-charts.com · kişisel araştırma.",
        ]
        quotas = {key: value[2] for key, value in zip(catalogs, discovered, strict=True)}
        with f.repository.sessions.begin() as db:
            ResearchStore.put(
                db,
                f"source-monitor:{stamp}",
                "source_monitor",
                SourceMonitor(
                    catalogs=stable,
                    quotas=quotas,
                    requests=f.repository.usage(),
                    licenses=REVIEWED,
                    lines=lines,
                ).model_dump(mode="json"),
                now,
            )
            ResearchStore.put(
                db,
                f"coverage:{stamp}",
                "coverage_matrix",
                {
                    "rows": [row.model_dump(mode="json") for row in matrix],
                },
                now,
            )
        comparable = {
            key: {
                "status": "verified" if value.catalog else "unavailable",
                "catalog": value.catalog,
            }
            if value.status in {"daily_budget_exhausted", "rate_limited"}
            else value.model_dump(mode="json")
            for key, value in stable.items()
        }
        fingerprint = sha256(
            json.dumps((comparable, REVIEWED), sort_keys=True).encode()
        ).hexdigest()
        return DataReport(
            title="Futbol veri kaynakları",
            status="incelendi",
            competition="multi",
            season=f.current,
            lines=lines,
            fingerprint=fingerprint,
            coverage={row.competition: row.observed for row in current},
        )

    def lines(self, operation: str) -> list[str]:
        if operation == "footballresearchsources":
            return [f"{key} · {value}" for key, value in REVIEWED.items()]
        reports = self.store.latest("source_monitor")
        if operation == "footballdatastatus":
            lines = reports[0].get("lines") if reports else None
            return (
                [str(line) for line in lines]
                if isinstance(lines, list)
                else ["Doğrulanmış veri araştırma raporu henüz yok."]
            )
        now = datetime.now(UTC)
        rows = [
            measure(
                key, self.football.current, "canonical", self.football.records(competition=key), now
            )
            for key in self.football.enabled
        ]
        return [
            f"{row.competition} · UTC eksik {row.observed - row.utc} · "
            f"geçmiş tarihli sonuç eksik {row.past_without_result} · {row.quality}"
            for row in rows
        ] + ["Oyuncu uygunluğu ve haberler için doğrulanmış güncel kapsam yok."]
