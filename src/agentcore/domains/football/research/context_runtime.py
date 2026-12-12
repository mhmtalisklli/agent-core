"""Connect prospective contextual predictions to the normal daily research path."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any
from uuid import UUID
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.canonical import field_source
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.math import Scores, goal_threshold, score, valid
from agentcore.domains.football.repositories import ObservationRow, identity
from agentcore.domains.football.research.calendar_pressure import (
    UEFA,
    Calendar,
    Pressure,
    europe_versions,
)
from agentcore.domains.football.research.context_decision import Pair
from agentcore.domains.football.research.context_lifecycle import (
    OBSERVATION,
    PROGRESS,
    SETTLEMENT,
    SHADOW,
    TRANSITION,
    Cohort,
    ModelRef,
    Transition,
    active,
    enroll,
    fallback,
    finish,
    latest,
    monitor,
    pending,
    supersede_unusable_open_cohort,
    verified,
)
from agentcore.domains.football.research.context_model import (
    FAMILIES,
    TARGETS,
    VERSION,
    Artifact,
    Family,
    Law,
    fingerprint,
)
from agentcore.domains.football.research.context_training import (
    goal_offsets,
    goal_outcome,
    learn,
    predictors,
)
from agentcore.domains.football.research.durable_fixtures import durable_groups
from agentcore.domains.football.research.events import (
    Definition,
    GoalForecast,
    ModelIdentity,
    Registry,
    goal_forecast,
)
from agentcore.domains.football.research.features import Feature, FeatureState, label
from agentcore.domains.football.research.store import ResearchRow, ResearchStore

if TYPE_CHECKING:
    from agentcore.domains.football.daily.service import DailyMatch
    from agentcore.domains.football.services import FootballService


ISTANBUL = ZoneInfo("Europe/Istanbul")


class Applied(Contract):
    ref: ModelRef
    transition: str
    training_through: AwareDatetime
    law: Law
    effects: dict[str, dict[str, float]]
    metrics: dict[str, Scores] = {}

    def comparison(self, registry: Registry) -> GoalForecast:
        return goal_forecast(
            ModelIdentity(
                name=VERSION,
                version=VERSION,
                feature_schema="calendar-pressure-v1",
                artifact=self.ref.artifact,
            ),
            self.training_through,
            (self.law.rates[0], self.law.rates[1]),
            registry,
            artifact_record=self.ref.artifact,
            status="approved",
            rho=self.law.rho,
            matrix=self.law.goal_matrix(),
            inputs={k: tuple(v) for k, v in self.effects.items()},
        ).model_copy(update={"calibration": "context-joint-prospective"})


class Probe(Contract):
    fixture: str
    competition: str
    kickoff: AwareDatetime
    frozen_at: AwareDatetime
    cutoff: AwareDatetime
    forecast_record: str
    cohort: str
    family: Family
    model: ModelRef
    comparator: str
    available: bool
    promotion_eligible: bool = False
    law: Law | None = None
    blocker: str | None = Field(default=None, exclude_if=lambda x: x is None)
    champion: dict[str, list[float]] = {}
    seal: str = Field(default="", exclude_if=lambda x: not x)

    def key(self) -> str:
        return f"context-shadow:{fingerprint((self.cohort, self.fixture))}"

    def digest(self) -> str:
        return fingerprint(self.model_dump(mode="json", exclude={"seal"}))

    def record(self, db: Session) -> None:
        row = self.model_copy(update={"seal": self.digest()})
        ResearchStore.put(db, self.key(), SHADOW, row.model_dump(mode="json"), self.frozen_at)


def event_definitions(registry: Registry, family: Family) -> dict[str, Definition]:
    base = registry.goals() if family == "goals" else {}
    for target in TARGETS[family]:
        if target not in base:
            base.update(registry.count(target))
    return {key: value for key, value in base.items() if key != "scoreline"}


def event_scores(
    rows: list[Pair],
    family: Family,
    registry: Registry,
) -> dict[str, dict[str, Scores]]:
    by_league: dict[str, list[Pair]] = defaultdict(list)
    for row in rows:
        by_league[row.competition].append(row)
    return {
        league: {
            name: score(
                [
                    (
                        list(goal_threshold(row.candidate[event.family], event.minimum))
                        if event.minimum
                        else row.candidate[event.family],
                        int(row.actual[event.family] >= event.minimum)
                        if event.minimum
                        else row.actual[event.family],
                    )
                    for row in batch
                ],
                count=event.operation == "count",
            )
            for name, event in event_definitions(registry, family).items()
        }
        for league, batch in by_league.items()
        if len(batch) >= 30
    }


@dataclass(frozen=True)
class Lane:
    cohort: str
    family: Family
    artifact: Artifact
    ref: ModelRef
    previous: Artifact | None = None


def old_probabilities(match: DailyMatch, family: Family) -> tuple[str, dict[str, list[float]]]:
    from agentcore.domains.football.research.forecast_values import count_distribution

    reviews = match.factor_review
    probs = {}
    if family == "goals":
        model = match.comparison and (match.comparison.challenger or match.comparison.reference)
        if model:
            probs = {k: v for k, v in model.probabilities.items() if k in TARGETS[family]}
        else:
            probs = dict(match.probabilities)
        if reviews:
            for period, distribution in reviews.period_probabilities.items():
                target = f"{period}_goals"
                if target in TARGETS[family] and distribution.get("total_goals"):
                    probs[target] = distribution["total_goals"]
        signature = model.identity.artifact if model else match.model
    else:
        signature = reviews.dataset if reviews and reviews.dataset else "existing_count_models"
    labels = []
    for target in TARGETS[family]:
        if target in probs:
            continue
        active_counts = [
            value for value in match.count_forecasts if value.active and value.category == target
        ]
        if len(active_counts) == 1:
            own = active_counts[0]
            probs[target] = count_distribution(own.mean, own.dispersion)
            labels.append(own.candidate)
        elif reviews and (own_review := reviews.categories.get(target)) is not None:
            if own_review.research_mean is not None:
                probs[target] = count_distribution(own_review.research_mean, own_review.dispersion)
                labels.append(str(own_review.model))
    return fingerprint((signature, labels)), probs


def project(
    law: Law | None,
    registry: Registry,
    family: Family,
) -> dict[str, list[float]]:
    if not law:
        return {}
    return {key: value for key, value in law.project(registry)[1].items() if key in TARGETS[family]}


class Prepared:
    def __init__(
        self,
        db: Session,
        groups: Mapping[str, list[Fixture]],
        cutoff: datetime,
        registry: Registry,
        *,
        football: FootballService | None = None,
    ) -> None:
        self.db, self.cutoff, self.registry = db, cutoff, registry
        self.operational_groups = groups
        self.active = {key: active(db, key, cutoff) for key in FAMILIES}
        self.candidates = {key: pending(db, key, cutoff) for key in FAMILIES}
        self.open, pitch_versions, _ = (
            durable_groups(db, groups, cutoff)
            if (any(self.active.values()) or any(self.candidates.values()))
            else ({}, [], {})
        )
        self.durable_ids = {identity(item): item for batch in self.open.values() for item in batch}
        versions = europe_versions(db, cutoff, full_calendar=football is not None)
        items = {identity(item): item for batch in groups.values() for item in batch}
        from agentcore.domains.football.research.player_evidence import prepare as players_at

        players = players_at(football, db, items, cutoff) if football else None
        self.calendar = Calendar(items.values(), versions, players=players)
        self.open_calendar = Calendar(
            (item for items in self.open.values() for item in items),
            sorted([*versions, *pitch_versions], key=lambda row: row[0]),
            durable_only=True,
        )
        self.states: dict[tuple[str, bool], FeatureState] = {}

    def fixture_blocker(self, fixture: Fixture) -> str | None:
        item = self.durable_ids.get(identity(fixture))
        if not item:
            return "durable_match_mapping_missing"
        if not item.kickoff or item.kickoff != fixture.kickoff:
            return "durable_kickoff_missing_or_conflicting"
        if item.status not in {"scheduled", "listed"}:
            return "durable_schedule_status_unverified"
        return None

    def data(self, fixture: Fixture, *, durable: bool) -> tuple[Feature, Pressure] | None:
        from agentcore.domains.football.daily.service import pregame_state

        league = fixture.competition
        groups = self.open if durable else self.operational_groups
        if league in UEFA or league not in groups:
            return None
        if durable and self.fixture_blocker(fixture):
            return None
        scope = (league, durable)
        if scope not in self.states:
            self.states[scope] = pregame_state(groups[league], self.cutoff)
        feature = self.states[scope].feature(fixture, self.cutoff, "prospective")
        calendar = self.open_calendar if durable else self.calendar
        pressure = calendar.pressure(fixture, self.cutoff)
        if min(feature.home_games, feature.away_games) < 2 or not (
            pressure.home.previous and pressure.away.previous
        ):
            return None
        return feature, pressure

    def prediction(
        self, model: Artifact, fixture: Fixture, *, durable: bool = True
    ) -> tuple[Law, dict[str, dict[str, float]]] | None:
        if (data := self.data(fixture, durable=durable)) is None:
            return None
        feature, pressure = data
        values = predictors(feature, pressure)
        offsets = (
            goal_offsets(feature) if model.family == "goals" else {key: 1.0 for key in model.heads}
        )
        law = model.predict(fixture.competition, values, offsets)
        law.project(self.registry)
        return law, model.effects(values, fixture.competition)

    def get_active(
        self,
        family: Family,
        now: datetime,
        run: UUID | None,
    ) -> tuple[Transition, Artifact] | None:
        state = self.active[family]
        if state and state.current:
            model, reason = verified(self.db, state.current, now, self.registry, family)
            if reason:
                state = fallback(self.db, state, now, self.registry, reason, run)
                model = (
                    verified(self.db, state.current, now, self.registry, family)[0]
                    if state.current
                    else None
                )
                self.active[family] = state
            if model:
                return state, model
        return None

    def apply(
        self,
        fixture: Fixture,
        match: DailyMatch,
        now: datetime,
        run: UUID | None,
    ) -> DailyMatch:
        pressure = self.calendar.pressure(fixture, self.cutoff)
        output: dict[str, Applied] = {}
        if match.probabilities:
            for family in FAMILIES:
                if (selected := self.get_active(family, now, run)) is None:
                    continue
                state, model = selected
                assert state.current
                try:
                    calculation = self.prediction(model, fixture)
                except (ValueError, ArithmeticError):
                    # The failed forecast is discarded before anything is published.
                    state = fallback(
                        self.db, state, now, self.registry, "invalid_runtime_distribution", run
                    )
                    self.active[family] = state
                    calculation = None
                    if state.current:
                        prior, _ = verified(self.db, state.current, now, self.registry, family)
                        if prior:
                            model = prior
                            try:
                                calculation = self.prediction(prior, fixture)
                            except (ValueError, ArithmeticError):
                                self.active[family] = fallback(
                                    self.db,
                                    state,
                                    now,
                                    self.registry,
                                    "rollback_target_failed",
                                    run,
                                )
                if calculation and state.current:
                    cards = self.scorecards(state, match.competition, now)
                    law, effects = calculation
                    output[family] = Applied(
                        ref=state.current,
                        transition=state.key(),
                        training_through=model.training_through,
                        law=law,
                        effects=effects,
                        metrics=cards,
                    )
        return match.model_copy(update={"calendar_pressure": pressure, "context_models": output})

    def scorecards(self, state: Transition, competition: str, now: datetime) -> dict[str, Scores]:
        review = state.review if state.action == "activated" else None
        if review is None and state.action == "rolled_back" and state.current:
            original = self.db.scalar(
                select(ResearchRow)
                .where(
                    ResearchRow.kind == TRANSITION,
                    ResearchRow.data["action"].astext == "activated",
                    ResearchRow.data["current"]["artifact"].astext == state.current.artifact,
                    ResearchRow.created_at <= now,
                )
                .order_by(ResearchRow.created_at.desc())
                .limit(1)
            )
            review = Transition.model_validate(original.data).review if original else None
        return review.scorecards.get(competition, {}) if review else {}

    def prepare_rows(
        self,
        fixtures: Mapping[str, Fixture],
        rows: list[DailyMatch],
        now: datetime,
        run: UUID | None,
        *,
        daily: bool,
    ) -> list[DailyMatch]:
        before = self.active.copy()
        prepared = [self.apply(fixtures[row.fixture], row, now, run) for row in rows]
        if daily:
            served = [
                item for item in prepared if item.probabilities and item.competition not in UEFA
            ]
            for family in FAMILIES:
                state = self.active[family]
                if not state or not state.current or len(served) < 10:
                    continue
                covered = sum(family in item.context_models for item in served)
                if covered < 0.90 * len(served):
                    self.active[family] = fallback(
                        self.db,
                        state,
                        now,
                        self.registry,
                        "critical_input_coverage_lost",
                        run,
                    )
        if self.active != before:
            prepared = [self.apply(fixtures[row.fixture], row, now, run) for row in rows]
            prepared = [
                row.model_copy(
                    update={
                        "context_models": {
                            key: result
                            for key, result in row.context_models.items()
                            if (state := self.active[result.law.family])
                            and state.current == result.ref
                        }
                    }
                )
                for row in prepared
            ]
        return prepared

    def audit(self, fixture: Fixture, match: DailyMatch, created: datetime) -> list[str]:
        if match.calendar_pressure != self.calendar.pressure(fixture, self.cutoff):
            return ["unreproducible_calendar_evidence"]
        for managed in match.context_models.values():
            saved = self.db.get(ResearchRow, managed.transition)
            if not saved or saved.kind != TRANSITION or saved.created_at > created:
                return ["unverified_context_activation"]
            state = Transition.model_validate(saved.data)
            if state.current != managed.ref or state.family != managed.law.family:
                return ["unverified_context_activation"]
            if managed.metrics != self.scorecards(state, match.competition, created):
                return ["unreproducible_context_validation"]
            model, _ = verified(self.db, managed.ref, created, self.registry, state.family)
            try:
                result = self.prediction(model, fixture) if model else None
                if (
                    not model
                    or model.training_through != managed.training_through
                    or result
                    != (
                        managed.law,
                        managed.effects,
                    )
                ):
                    return ["unreproducible_activated_weights"]
            except (ValueError, ArithmeticError):
                return ["invalid_activated_distribution"]
        return []

    def freeze(
        self,
        fixture: Fixture,
        match: DailyMatch,
        run_key: str,
        now: datetime,
        *,
        daily: bool,
    ) -> None:
        if not match.probabilities or not match.kickoff or now >= match.kickoff:
            return
        for family in FAMILIES:
            state = self.active[family]
            cohort = self.candidates[family]
            if cohort and cohort.start <= self.cutoff <= now < match.kickoff < cohort.end:
                if artifact := verified(self.db, cohort.model, now, self.registry, family)[0]:
                    self.freeze_lane(
                        Lane(cohort.key(), family, artifact, cohort.model),
                        fixture,
                        match,
                        run_key,
                        now,
                    )
            if (
                daily
                and state
                and state.current
                and (activated := state.current.activated_at)
                and activated <= self.cutoff
            ):
                window = (match.kickoff - activated) // OBSERVATION
                key = f"context-monitor:{family}:{state.sequence}:{window}"
                if artifact := verified(self.db, state.current, now, self.registry, family)[0]:
                    previous = (
                        verified(self.db, state.rollback, now, self.registry, family)[0]
                        if state.rollback
                        else None
                    )
                    self.freeze_lane(
                        Lane(key, family, artifact, state.current, previous),
                        fixture,
                        match,
                        run_key,
                        now,
                        monitoring=True,
                    )

    def freeze_lane(
        self,
        lane: Lane,
        fixture: Fixture,
        match: DailyMatch,
        run_key: str,
        now: datetime,
        *,
        monitoring: bool = False,
    ) -> None:
        family = lane.family
        applied = match.context_models.get(family)
        name, comparator = old_probabilities(match, family)
        model = applied.law if applied else None
        if not monitoring and applied:
            name, comparator = applied.ref.artifact, project(applied.law, self.registry, family)
        law = model if monitoring else None
        promoting = bool(law)
        try:
            if not monitoring:
                result = self.prediction(lane.artifact, fixture)
                promoting = result is not None
                if result is None:
                    # Restricted live inputs may support local research, but this forecast
                    # can never enter the durable production admission population.
                    result = self.prediction(lane.artifact, fixture, durable=False)
                law = result[0] if result else None
            elif lane.previous:
                result = self.prediction(lane.previous, fixture)
                name = lane.previous.key()
                comparator = project(result[0] if result else None, self.registry, family)
        except (ValueError, ArithmeticError):
            law = None
        blocker = None
        comparable = set(TARGETS[family]) <= comparator.keys()
        if not promoting:
            blocker = self.fixture_blocker(fixture) or "durable_prior_form_or_calendar_missing"
        elif law is None:
            blocker = "invalid_model_distribution"
        elif not comparable:
            blocker = "incomplete_active_comparator"
        assert match.kickoff
        Probe(
            fixture=match.fixture,
            competition=match.competition,
            kickoff=match.kickoff,
            frozen_at=now,
            cutoff=self.cutoff,
            forecast_record=run_key,
            cohort=lane.cohort,
            family=family,
            model=lane.ref,
            comparator=name,
            law=law,
            available=bool(comparator),
            promotion_eligible=promoting and law is not None and comparable,
            blocker=blocker,
            champion=comparator,
        ).record(self.db)


def apply_comparison(match: DailyMatch, registry: Registry) -> DailyMatch:
    managed = match.context_models.get("goals")
    if managed and match.comparison:
        return match.model_copy(
            update={
                "comparison": match.comparison.model_copy(
                    update={
                        "challenger": managed.comparison(registry),
                        "missing_challenger": None,
                    }
                )
            }
        )
    return match


def proofs(
    football: FootballService,
    db: Session,
    cohort: str,
    registry: Registry,
    now: datetime,
    family: Family,
    ref: ModelRef,
    since: datetime,
    until: datetime,
    *,
    learning: bool = False,
) -> tuple[list[Pair], int, tuple[str, ...], bool]:
    from agentcore.domains.football.daily.evaluation import collect_outcome
    from agentcore.domains.football.daily.outcomes import proposed_result, score_conflicts
    from agentcore.domains.football.pitch_bulk import cached_listings, match_evidence_many

    saved = list(
        db.scalars(
            select(ResearchRow).where(
                ResearchRow.kind == SHADOW, ResearchRow.data["cohort"].astext == cohort
            )
        )
    )
    if not saved:
        return [], 0, (), False
    parsed = []
    corrupt = False
    for row in saved:
        try:
            probe = Probe.model_validate(row.data)
            if (
                probe.seal != probe.digest()
                or probe.key() != row.key
                or probe.model != ref
                or probe.family != family
                or probe.frozen_at != row.created_at
                or not since <= probe.cutoff <= probe.frozen_at < probe.kickoff < until
                or not all(valid(p) for p in probe.champion.values())
            ):
                raise ValueError("Invalid frozen record")
            if probe.law and probe.law.family != family:
                raise ValueError("Cross-family forecast")
            if probe.kickoff < now:
                parsed.append(probe)
        except (ValueError, ArithmeticError):
            corrupt = True
    audit: dict[str, set[str]] = defaultdict(set)
    rejected: dict[str, set[str]] = defaultdict(set)
    for proof in db.scalars(
        select(ResearchRow).where(
            ResearchRow.kind == "daily_audit",
            ResearchRow.data["record_key"].astext.in_({p.forecast_record for p in parsed}),
            ResearchRow.created_at <= now,
        )
    ):
        key = str(proof.data.get("record_key"))
        passed, flags = proof.data.get("passed"), proof.data.get("flags")
        if isinstance(passed, list):
            audit[key].update(item for item in passed if isinstance(item, str))
        if isinstance(flags, dict):
            rejected[key].update(flags)
    fixtures = {p.fixture for p in parsed}
    groups: dict[str, list[Fixture]] = defaultdict(list)
    for observation in db.scalars(
        select(ObservationRow)
        .where(
            ObservationRow.identity.in_(fixtures),
            ObservationRow.observed_at <= now,
        )
        .order_by(ObservationRow.revision.desc())
    ):
        groups[observation.identity].append(Fixture.model_validate(observation.payload))
    pitch = (
        match_evidence_many(football, fixtures, now, fields=("detail", "events", "stats"))
        if fixtures
        else {}
    )
    confirmations: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    if pitch:
        for receipt in cached_listings(football, now).values():
            listing, mapping = receipt.get("fixtures"), receipt.get("mapping")
            if not isinstance(listing, list) or not isinstance(mapping, dict):
                continue
            for provider_fixture in listing:
                if not isinstance(provider_fixture, dict):
                    continue
                entry = mapping.get(str(provider_fixture.get("id")))
                if isinstance(entry, dict) and (canonical := entry.get("canonical")) in fixtures:
                    confirmations[str(canonical)].append((provider_fixture, entry))
    conflicts = score_conflicts(db, now)
    rows, comparators, eligible = [], set(), 0
    for p in parsed:
        if p.fixture not in (audit[p.forecast_record] - rejected[p.forecast_record]):
            continue
        options = groups[p.fixture]
        if not options:
            continue
        item = options[0]
        actual = collect_outcome(
            item,
            p.kickoff,
            now,
            pitch.get(p.fixture, {}).get("stats", {}),
            conflict=conflicts.get(p.fixture),
        )
        if actual.score is None or actual.state != "settled":
            continue
        # An agreeing post-match revision from a distinct source independently verifies
        # the regulation score. Conflicts, changed kickoffs and later revisions are excluded.
        sources = {
            field_source(other, "result").provider
            for other in options
            if label(other) == actual.score
            and other.kickoff in {None, p.kickoff}
            and other.source_date == item.source_date
            and p.kickoff < field_source(other, "result").retrieved_at <= now
            and (
                family != "goals" or (other.result and other.result.half_time == actual.first_half)
            )
        }
        if "pitchapi" not in sources:
            data = pitch.get(p.fixture, {})
            for listing, mapping in confirmations[p.fixture]:
                verified_result, disagreement = proposed_result(
                    item.model_copy(update={"result": None}), listing, data, mapping, now
                )
                if disagreement:
                    continue
                if (
                    verified_result
                    and label(verified_result) == actual.score
                    and (
                        family != "goals"
                        or (
                            verified_result.result
                            and verified_result.result.half_time == actual.first_half
                            and data.get("events", {}).get("phase") == "post_match"
                        )
                    )
                ):
                    sources.add("pitchapi")
        targets = (
            goal_outcome(actual.score, actual.first_half) if family == "goals" else actual.counts
        )
        if (len(sources) < 2 and not learning) or not set(TARGETS[family]) <= targets.keys():
            continue
        try:
            distributions = project(p.law, registry, family)
        except (ValueError, ArithmeticError):
            corrupt = True
            continue
        if len(sources) >= 2:
            eligible += int(p.available)
            if learning and p.law:
                # A verified outcome can score a new family even before it has a
                # production comparator. This receipt is outside the admission statistic.
                observed_counts = {target: targets[target] for target in TARGETS[family]}
                result_key = fingerprint((p.key(), observed_counts))
                ResearchStore.put(
                    db,
                    f"context-observation:{result_key}",
                    "context_outcome_observation",
                    {
                        "artifact": p.model.artifact,
                        "family": family,
                        "fixture": p.fixture,
                        "forecast": p.key(),
                        "cohort": p.cohort,
                        "sources": list(sorted(sources)),
                        "admission_comparator": set(TARGETS[family]) <= p.champion.keys(),
                        "actual": {target: value for target, value in observed_counts.items()},
                        "scores": {
                            target: score(
                                [(distributions[target], value)],
                                count=target not in {"result", "both_score"},
                            ).model_dump(mode="json")
                            for target, value in observed_counts.items()
                        },
                    },
                    now,
                )
        if (
            (not learning and not p.promotion_eligible)
            or not p.law
            or not set(TARGETS[family]) <= p.champion.keys()
        ):
            continue
        comparators.add(p.comparator)
        rows.append(
            Pair(
                p.fixture,
                p.kickoff.astimezone(ISTANBUL).date(),
                p.competition,
                targets,
                distributions,
                p.champion,
            )
        )
    return rows, eligible, tuple(sorted(comparators)), corrupt


def progress(
    football: FootballService,
    db: Session,
    candidate: Cohort,
    registry: Registry,
    now: datetime,
) -> None:
    prior = latest(db, PROGRESS, now, candidate.family)
    if prior and now - prior.created_at < timedelta(hours=12):
        return
    rows, eligible, comparators, corrupt = proofs(
        football,
        db,
        candidate.key(),
        registry,
        now,
        candidate.family,
        candidate.model,
        candidate.start,
        candidate.end,
        learning=True,
    )
    if corrupt or not rows:
        return
    if (
        prior
        and prior.data.get("cohort") == candidate.key()
        and prior.data.get("paired") == len(rows)
    ):
        return
    metrics: Payload = {}
    for target in TARGETS[candidate.family]:
        current = score([(row.candidate[target], row.actual[target]) for row in rows])
        incumbent = score([(row.champion[target], row.actual[target]) for row in rows])
        metrics[target] = {
            "candidate_log_loss": current.log_loss,
            "champion_log_loss": incumbent.log_loss,
            "candidate_ece": current.ece,
            "champion_ece": incumbent.ece,
        }
    population = tuple(sorted(row.fixture for row in rows))
    ResearchStore.put(
        db,
        f"context-learning:{fingerprint((candidate.key(), population))}",
        PROGRESS,
        {
            "cohort": candidate.key(),
            "family": candidate.family,
            "kind": "research_only",
            "paired": len(rows),
            "eligible_verified_outcomes": eligible,
            "compared_models": list(comparators),
            "metrics": metrics,
        },
        now,
    )


def cycle(
    football: FootballService,
    groups: Mapping[str, list[Fixture]],
    now: datetime,
    run: UUID | None,
    *,
    force_training: bool = False,
) -> Payload:
    registry = Registry.load()
    sessions = football.repository.sessions
    from agentcore.domains.football.research.durable_counts import learn_counts
    from agentcore.domains.football.research.durable_variants import stage_goal_variants

    with sessions.begin() as db:
        permitted, pitch_versions, input_receipt = durable_groups(db, groups, now)
        versions = sorted([*europe_versions(db, now), *pitch_versions], key=lambda row: row[0])
        reached = learn(
            db, groups, versions, now, registry, force=force_training, eligible_groups=permitted
        )
        trainers = learn_counts(football, db, permitted, versions, now, registry)
        variants: list[Payload] = []
        if isinstance(key := reached.get("artifact"), str) and (source := db.get(ResearchRow, key)):
            variants = stage_goal_variants(
                db, Artifact.model_validate(source.data), permitted, versions, now, registry
            )
    operations: dict[str, str] = {}
    with sessions.begin() as db:
        for family in FAMILIES:
            state = active(db, family, now)
            candidate = pending(db, family, now)
            if candidate and candidate.due > now:
                progress(football, db, candidate, registry, now)
            if candidate and candidate.due <= now:
                rows, eligible, comparators, corrupt = proofs(
                    football,
                    db,
                    candidate.key(),
                    registry,
                    now,
                    family,
                    candidate.model,
                    candidate.start,
                    candidate.end,
                )
                review = finish(
                    db,
                    candidate,
                    rows,
                    eligible,
                    comparators,
                    now,
                    registry,
                    run,
                    event_scores(rows, family, registry),
                    corrupt=corrupt,
                )
                if review:
                    operations[family] = review.evaluation.status
            if state and state.current and (start := state.current.activated_at):
                artifact, problem = verified(db, state.current, now, registry, family)
                if problem:
                    fallback(db, state, now, registry, problem, run)
                    operations[family] = problem
                elif artifact and now - start >= OBSERVATION + SETTLEMENT:
                    due_windows = (now - start - SETTLEMENT) // OBSERVATION
                    window = next(
                        (
                            index
                            for index in range(due_windows)
                            if not db.get(
                                ResearchRow, f"context-monitor:{family}:{state.sequence}:{index}"
                            )
                        ),
                        None,
                    )
                    if window is None:
                        continue
                    start += OBSERVATION * window
                    end = start + OBSERVATION
                    key = f"context-monitor:{family}:{state.sequence}:{window}"
                    if not db.get(ResearchRow, key):
                        rows, eligible, comparators, corrupt = proofs(
                            football,
                            db,
                            key,
                            registry,
                            now,
                            family,
                            state.current,
                            start,
                            end,
                        )
                        if corrupt:
                            fallback(db, state, now, registry, "invalid_monitor_forecast", run)
                        else:
                            monitor(
                                db,
                                state,
                                window,
                                rows if len(comparators) <= 1 else [],
                                eligible,
                                now,
                                registry,
                                run,
                            )
        # Previously measured methods remain in the queue even when a new base is fitted.
        # Each specification must pass the historical screen and then use the same independent
        # prospective gate against the model actually deployed at forecast time.
        queued = db.scalars(
            select(ResearchRow)
            .where(
                ResearchRow.kind == "context_calendar_study",
                ResearchRow.data["state"].astext == "ready_for_shadow",
                ResearchRow.created_at >= now - timedelta(days=100),
            )
            .order_by(ResearchRow.created_at.desc(), ResearchRow.key)
        )
        staged = [entry.data for entry in queued]
        for proof in [*staged, reached, *trainers]:
            if proof.get("state") not in {"trained", "ready_for_shadow"}:
                continue
            if isinstance(artifact_key := proof.get("artifact"), str) and (
                row := db.get(ResearchRow, artifact_key)
            ):
                try:
                    artifact = Artifact.model_validate(row.data)
                    if artifact.family == "goals":
                        supersede_unusable_open_cohort(db, artifact, now)
                    if candidate := enroll(db, artifact, now, registry):
                        operations[candidate.family] = "shadow"
                except ValueError:
                    operations["artifact"] = "artifact_invalid"
    return {
        "state": str(reached.get("state", "pending")),
        "operations": dict(operations),
        "inputs": dict(input_receipt),
        "method_candidates": len(variants) + sum(bool(item.get("recipe")) for item in trainers),
    }
