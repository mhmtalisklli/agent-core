"""Purpose-aware evidence resolution for the joint football challenger."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from statistics import mean
from typing import Literal

from pydantic import AwareDatetime, Field, model_validator
from sqlalchemy import case, select
from sqlalchemy.orm import Session, sessionmaker

from agentcore.contracts import Contract
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.advanced import regulation_statistics
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.features import label
from agentcore.domains.football.statpal_access import Trial
from agentcore.domains.football.statpal_catalog import dictionary, items, latest_catalog, native_id
from agentcore.domains.football.statpal_evidence import MatchEvidence, number
from agentcore.domains.football.statpal_scope import season_year
from agentcore.domains.football.statpal_store import StatPalObservationRow, retained
from agentcore.domains.football.statpal_temporal import training_matches

type Source = Literal["pitchapi", "statpal", "existing_vector"]
type Phase = Literal["pre_match", "post_match"]
SIDES = ("home", "away")
STATPAL_FIELDS = {
    "corners": ("corners", "total"),
    "shots": ("shots", "total"),
    "shots_on_target": ("shots", "ongoal"),
    "shots_in_box": ("shots", "insidebox"),
    "shots_blocked": ("shots", "blocked"),
    "fouls": ("fouls", "total"),
    "yellow_cards": ("yellowcards", "total"),
    "red_cards": ("redcards", "total"),
}
PITCH_FIELDS = {
    "corners": "corners",
    "shots": "total_shots",
    "shots_on_target": "ShotsOnTarget",
    "fouls": "fouls",
    "yellow_cards": "yellow_cards",
    "red_cards": "red_cards",
}
MIN_AGREEMENT = 0.98
MIN_OVERLAP = 100


class Observation(Contract):
    fixture: str
    field: str
    value: float = Field(allow_inf_nan=False)
    definition: str
    source: Source
    phase: Phase
    available_at: AwareDatetime
    retrieved_at: AwareDatetime
    expires_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def require_expiry(self) -> "Observation":
        if self.source == "statpal" and self.expires_at is None:
            raise ValueError("Trial observations require an expiry")
        return self


def available_inputs(
    cells: Iterable[Observation],
    cutoff: datetime,
    now: datetime,
    phase: Phase,
    *,
    trial_research: bool = False,
    conflicts: set[str] | None = None,
) -> dict[str, Observation]:
    """Resolve only fields already observable at the decision time and usable today."""
    by_field: dict[str, list[Observation]] = defaultdict(list)
    for item in cells:
        if (
            item.phase == phase
            and max(item.available_at, item.retrieved_at) <= cutoff <= now
            and (item.expires_at is None or (trial_research and now < item.expires_at))
        ):
            by_field[item.field].append(item)
    values = {}
    for field, evidence in by_field.items():
        if len({cell.definition for cell in evidence}) != 1:
            if conflicts is not None:
                conflicts.add(field)
            continue
        same_time = max(cell.available_at for cell in evidence)
        latest = [cell for cell in evidence if cell.available_at == same_time]
        if len({cell.value for cell in latest}) != 1:
            if conflicts is not None:
                conflicts.add(field)
            continue
        values[field] = min(latest, key=lambda cell: (cell.expires_at is not None, cell.source))
    return values


@dataclass(frozen=True)
class MatchData:
    stats: dict[str, tuple[int, int]]
    source: Source
    at: datetime
    expires: datetime | None = None

    def labels(self) -> dict[str, int]:
        result = {}
        for field, pair in self.stats.items():
            if field not in ("yellow_cards", "red_cards", "fouls"):
                result[f"home_{field}"], result[f"away_{field}"] = pair
            result[field] = sum(pair)
        return result


def pitch_counts(fixture: Fixture, document: Mapping[str, object]) -> MatchData | None:
    if document.get("phase") != "post_match" or document.get("status") != "observed":
        return None
    try:
        at = datetime.fromisoformat(str(document["available_at"]))
    except (KeyError, ValueError):
        return None
    if not at.tzinfo or fixture.kickoff is None or at <= fixture.kickoff:
        return None
    fields, _, _ = regulation_statistics(document.get("data"), fixture)
    return MatchData(
        {key: fields[name] for key, name in PITCH_FIELDS.items() if name in fields}, "pitchapi", at
    )


def statpal_counts(
    fixture: Fixture, observation: MatchEvidence, expires: datetime
) -> MatchData | None:
    observed = max(observation.available_at, observation.retrieved_at)
    after_match = (
        observed > fixture.kickoff if fixture.kickoff else observed.date() > fixture.source_date
    )
    if (
        observation.mapping.state != "matched"
        or observation.mapping.canonical != identity(fixture)
        or observation.regulation_score is None
        or observation.regulation_score != label(fixture)
        or observation.day != fixture.source_date
        or observation.competition != fixture.competition
        or season_year(observation.season) != season_year(fixture.season)
        or not after_match
    ):
        return None
    sides = dictionary(observation.details.get("team_stats"))
    pairs = {}
    for field, (metric, key) in STATPAL_FIELDS.items():
        home, away = (
            number(dictionary(dictionary(sides.get(side)).get(metric)).get(key)) for side in SIDES
        )
        if home is not None and away is not None:
            pairs[field] = home, away
    return MatchData(pairs, "statpal", observed, expires)


def equivalent_fields(
    reference: Mapping[str, MatchData],
    candidate: Mapping[str, MatchData],
    fit_fixtures: set[str],
) -> dict[str, tuple[int, int]]:
    support: Counter[str] = Counter()
    agreement: Counter[str] = Counter()
    for key in reference.keys() & candidate.keys() & fit_fixtures:
        left, right = reference[key].stats, candidate[key].stats
        for field in left.keys() & right.keys():
            support[field] += 1
            agreement[field] += left[field] == right[field]
    return {field: (agreement[field], total) for field, total in support.items()}


def compatible(agreement: Mapping[str, tuple[int, int]]) -> set[str]:
    return {
        field
        for field, (same, total) in agreement.items()
        if total >= MIN_OVERLAP and same / total >= MIN_AGREEMENT
    }


def counts_for_fit(
    pitch: MatchData | None, statpal: MatchData | None, safe: set[str]
) -> tuple[dict[str, int], set[str]]:
    canonical = pitch.labels() if pitch else {}
    if statpal is None:
        return canonical, set()
    add = MatchData(
        {k: v for k, v in statpal.stats.items() if k in safe},
        statpal.source,
        statpal.at,
        statpal.expires,
    ).labels()
    additions = {k: v for k, v in add.items() if k not in canonical}
    return canonical | additions, set(additions)


class EvidenceWindow:
    def __init__(
        self, matches: Mapping[str, Fixture], series: Mapping[str, tuple[MatchData, ...]]
    ) -> None:
        self.club_history: dict[str, list[tuple[datetime, list[Observation]]]] = defaultdict(list)
        for key in matches.keys() & series.keys():
            item = matches[key]
            if item.kickoff is None or label(item) is None:
                continue
            for index, side in enumerate((item.home, item.away)):
                rows = [
                    Observation(
                        fixture=key,
                        field=name,
                        value=pair[index],
                        definition=f"regulation_{name}_side_count",
                        source=record.source,
                        phase="post_match",
                        available_at=record.at,
                        retrieved_at=record.at,
                        expires_at=record.expires,
                    )
                    for record in series[key]
                    for name, pair in record.stats.items()
                ]
                self.club_history[side.id].append((item.kickoff, rows))
        for history in self.club_history.values():
            history.sort(key=lambda row: row[0], reverse=True)

    def resolve(
        self,
        fixture: Fixture,
        cutoff: datetime,
        now: datetime,
        approved: set[str],
        *,
        archive: bool = False,
        replay_statpal: bool = False,
    ) -> tuple[dict[str, float], set[str]]:
        features: dict[str, float] = {}
        licensed = set()
        for side, club in zip(SIDES, (fixture.home, fixture.away), strict=True):
            values: dict[str, list[Observation]] = defaultdict(list)
            for at, cells in self.club_history.get(club.id, ()):
                if at >= cutoff or (archive and at.date() >= cutoff.date()):
                    continue
                # Prefer the established reference for comparable fields. Source-specific
                # channels preserve a separate definition where agreement is unverified.
                pitch = [cell for cell in cells if cell.source == "pitchapi"]
                if archive:
                    # Replay only completed, prior-date events. This does not certify historical
                    # publication times. Direct pre-match evidence always uses the strict clock.
                    own = {cell.field: cell for cell in pitch}
                else:
                    own = available_inputs(pitch, cutoff, now, "post_match")
                if archive and replay_statpal:
                    extra = {
                        cell.field: cell
                        for cell in cells
                        if cell.source == "statpal"
                        and cell.retrieved_at <= now
                        and cell.expires_at is not None
                        and now < cell.expires_at
                    }
                else:
                    extra = available_inputs(
                        (cell for cell in cells if cell.source == "statpal"),
                        cutoff,
                        now,
                        "post_match",
                        trial_research=True,
                    )
                for field, cell in extra.items():
                    if field in approved:
                        own.setdefault(field, cell)
                    else:
                        own[f"statpal_{field}"] = cell
                for field, cell in own.items():
                    if len(values[field]) < 6:
                        values[field].append(cell)
            for field, cells in values.items():
                if len(cells) < 2:
                    continue
                column = f"{side}.observed_{field}"
                features[column] = mean(cell.value for cell in cells)
                if any(cell.expires_at for cell in cells):
                    licensed.add(column)
        return features, licensed


def statpal_archive(
    sessions: sessionmaker[Session], trial: Trial, cutoff: datetime
) -> tuple[dict[str, MatchEvidence], dict[tuple[str, str], str]]:
    storage = StatPalObservationRow
    fixture_map: dict[tuple[str, str], str] = {}
    with sessions() as db:
        batches = [
            (payload, expiry)
            for payload, expiry in db.execute(
                select(storage.payload, storage.retain_until)
                .where(
                    storage.scope.in_(("stats", "fixtures")),
                    storage.retrieved_at <= cutoff,
                    storage.retain_until == trial.end_at(),
                    retained(cutoff),
                )
                .order_by(
                    case((storage.scope == "stats", 0), else_=1),
                    storage.retrieved_at.desc(),
                    storage.key,
                )
                .execution_options(yield_per=30)
            )
        ]
        for payload in db.scalars(
            select(storage.payload)
            .where(
                storage.scope == "fixtures",
                storage.retrieved_at <= cutoff,
                storage.retain_until == trial.end_at(),
                retained(cutoff),
            )
            .order_by(storage.retrieved_at.desc())
        ):
            for raw in items(payload.get("matches")):
                mapping = dictionary(raw.get("mapping"))
                if mapping.get("state") == "matched" and isinstance(
                    key := mapping.get("canonical"), str
                ):
                    fixture_map.setdefault(
                        (str(raw.get("competition")), str(raw.get("provider_match"))), key
                    )
    return training_matches(batches)[0], fixture_map


def statpal_availability(
    sessions: sessionmaker[Session],
    trial: Trial,
    cutoff: datetime,
    fixture_map: Mapping[tuple[str, str], str],
) -> dict[str, list[Observation]]:
    storage = StatPalObservationRow
    entries: dict[str, list[Observation]] = defaultdict(list)
    with sessions() as db:
        catalog = latest_catalog(db)
        if not catalog:
            return {}
        competitions = {item.statpal_id: item.competition for item in catalog.leagues}
        for snapshot in db.scalars(
            select(storage)
            .where(
                storage.scope == "availability",
                storage.retrieved_at <= cutoff,
                storage.retain_until == trial.end_at(),
                retained(cutoff),
            )
            .order_by(storage.retrieved_at)
        ):
            try:
                at = max(
                    snapshot.retrieved_at,
                    datetime.fromisoformat(str(snapshot.payload.get("available_at"))),
                )
            except (ValueError, TypeError):
                continue
            if at > cutoff:
                continue
            for league in items(snapshot.payload.get("content")):
                competition = competitions.get(native_id(league.get("id")) or "", "")
                for match in items(league.get("match")):
                    key = fixture_map.get((competition, native_id(match.get("main_id")) or ""))
                    if not key:
                        continue
                    for side in SIDES:
                        data = dictionary(dictionary(match.get(side)).get("sidelined"))
                        for status in ("to_miss", "questionable"):
                            column = f"{side}.reported_{status}"
                            players = items(dictionary(data.get(status)).get("player")) or items(
                                data.get(status)
                            )
                            identified = {
                                p
                                for item in players
                                for player in (items(item.get("player")) or [item])
                                if (p := native_id(player.get("id")))
                            }
                            if identified:
                                entries[key].append(
                                    Observation(
                                        fixture=key,
                                        field=column,
                                        value=len(identified),
                                        definition="reported_player_availability_count",
                                        source="statpal",
                                        phase="pre_match",
                                        available_at=at,
                                        retrieved_at=snapshot.retrieved_at,
                                        expires_at=trial.end_at(),
                                    )
                                )
    return dict(entries)
