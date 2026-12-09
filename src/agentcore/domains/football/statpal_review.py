"""Ephemeral cross-source audit of identical regulation fixtures."""

from collections import Counter
from datetime import UTC, date, datetime, time, timedelta
from statistics import mean
from typing import TYPE_CHECKING

from agentcore.contracts import Payload
from agentcore.domains.football.daily.advanced import count_labels, regulation_statistics
from agentcore.domains.football.daily.evaluation import Settlement, current_evaluations
from agentcore.domains.football.pitch_bulk import match_evidence_many
from agentcore.domains.football.providers import ProviderFault
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.store import ResearchStore
from agentcore.domains.football.statpal_access import client_for
from agentcore.domains.football.statpal_catalog import discover, latest_catalog
from agentcore.domains.football.statpal_evidence import (
    comparable_totals,
    match_rows,
    normalize_match,
)
from agentcore.providers.efficiency import digest

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService


def audit_day(football: "FootballService", competition: str, day: date) -> Payload:
    now = datetime.now(UTC)
    sessions = football.repository.sessions
    client = client_for(sessions)
    with sessions() as db:
        catalog = latest_catalog(db)
    if not catalog or competition in catalog.unresolved:
        catalog = discover(client, football.enabled, probe=True)
    league = next((row for row in catalog.leagues if row.competition == competition), None)
    if not league:
        raise ProviderFault("statpal_competition_unresolved")
    season = football.current
    canonical = {
        identity(row): row
        for row in football.repository.fixtures(competition, season)
        if row.source_date == day
    }
    body = client.fetch(
        "stats", {"league": league.statpal_id, "date": day.strftime("%d.%m.%Y")}, probe=True
    )
    samples = [
        match
        for value in match_rows(body, "stats")
        if (
            match := normalize_match(
                value, competition, league.active_season, canonical.values(), now
            )
        )
        and match.day == day
    ]
    linked = {
        match.mapping.canonical
        for match in samples
        if match.mapping.canonical and match.mapping.state == "matched"
    }
    pitch = match_evidence_many(football, linked, now, fields=("stats",), observed_post_match=True)
    start = datetime.combine(day, time.min, UTC)
    with sessions() as db:
        settlements = [
            Settlement.model_validate(row.data)
            for row in current_evaluations(
                db,
                competition=competition,
                start=start - timedelta(days=1),
                end=start + timedelta(days=2),
                as_of=now,
            )
            if row.data.get("fixture") in linked
        ]
    originals: dict[str, float] = {}
    for entry in sorted(settlements, key=lambda row: row.forecast_at):
        if not entry.kickoff or entry.forecast_at >= entry.kickoff:
            continue
        candidate = next(
            (
                value.expected
                for value in entry.evaluations
                if value.event == "shots"
                and value.operation == "count"
                and value.expected is not None
            ),
            None,
        )
        if candidate is not None:
            originals.setdefault(entry.fixture, candidate)
    comparable: Counter[str] = Counter()
    disagreements: Counter[str] = Counter()
    features: Counter[str] = Counter()
    offsets: list[int] = []
    shot_errors: list[float] = []
    shot_baseline: list[float] = []
    for match in samples:
        features.update(match.details.keys())
        fixture = match.mapping.canonical
        if fixture not in linked or fixture is None or match.regulation_score is None:
            continue
        reference = canonical[fixture]
        if reference.kickoff and match.provider_clock == reference.kickoff.astimezone(UTC).strftime(
            "%H:%M"
        ):
            comparable["utc_clock_matches"] += 1
        observed = comparable_totals(match.details)
        details = pitch.get(fixture, {}).get("stats", {})
        numbers, _, _ = regulation_statistics(details.get("data"), reference)
        pitch_values = count_labels(numbers)
        if reference.source.provider == "football_data" or (
            reference.corroboration and reference.corroboration.provider == "football_data"
        ):
            comparable["football_data_canonical_links"] += 1
        for name, value in observed.items():
            if name in pitch_values:
                comparable[name] += 1
                disagreements[name] += int(value != pitch_values[name])
        if "shots" in observed and "shots" in pitch_values:
            offsets.append(observed["shots"] - pitch_values["shots"])
            if fixture in originals:
                shot_errors.append(originals[fixture] - observed["shots"])
                shot_baseline.append(originals[fixture] - pitch_values["shots"])
    report: Payload = {
        "competition": competition,
        "date": day.isoformat(),
        "source_matches": len(samples),
        "canonical_matches": len(canonical),
        "matched": len(linked),
        "mapping": dict(Counter(match.mapping.state for match in samples)),
        "field_coverage": dict(features),
        "comparable": dict(comparable),
        "disagreements": dict(disagreements),
        "mean_statpal_minus_pitch_shots": round(mean(offsets), 3) if offsets else None,
        "matched_original_predictions": len(shot_errors),
        "original_mean_shot_error_statpal": round(mean(shot_errors), 3) if shot_errors else None,
        "original_mean_shot_error_pitch": round(mean(shot_baseline), 3) if shot_baseline else None,
        "independent_upstream_verified": bool(
            client.trial and client.trial.independent_upstream_verified
        ),
        "interpretation": "paired_descriptive_source_audit",
    }
    with sessions.begin() as db:
        key = digest(report)
        ResearchStore.put(db, f"statpal-audit:{key}", "statpal_source_audit", report, now)
    return report
