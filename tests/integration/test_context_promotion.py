from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import select

from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation
from agentcore.domains.football.daily.service import DailyInput, DailyRun
from agentcore.domains.football.providers import team
from agentcore.domains.football.repositories import FootballRepository, identity
from agentcore.domains.football.research.context_decision import Pair, assess
from agentcore.domains.football.research.context_lifecycle import (
    OBSERVATION,
    SETTLEMENT,
    SHADOW,
    ModelRef,
    active,
    control,
    enroll,
    fallback,
    finish,
    inventory,
    monitor,
    stopped,
    verified,
)
from agentcore.domains.football.research.context_model import OPEN_RIGHTS, Artifact, Law, Rights
from agentcore.domains.football.research.context_training import ARTIFACT, STUDY, goal_outcome
from agentcore.domains.football.research.events import Registry
from agentcore.domains.football.research.factor_models import Fitted
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.domains.football.services import FootballService
from agentcore.platform.models import PlatformEventRow

BASE = datetime(2030, 2, 1, 9, tzinfo=UTC)
REGISTRY = Registry.load()


pytestmark = pytest.mark.postgres


def fixture(days=0, *, home="Arsenal", away="Chelsea", status="finished"):
    when = BASE + timedelta(days=days)
    return Fixture(
        competition="eng_pl",
        season="2029-30",
        home=team(home),
        away=team(away),
        source_date=when.date(),
        kickoff=when,
        status=status,
        result=MatchResult(home=2, away=1, half_time=(1, 1)) if status == "finished" else None,
        source=SourceObservation(
            provider="openfootball",
            source_id=str(days),
            retrieved_at=when + timedelta(hours=3),
            url="https://raw.githubusercontent.com/openfootball/football.json/test",
        ),
    )


def artifact(now=BASE, *, expired=False):
    return Artifact(
        family="goals",
        dataset=sha256(now.isoformat().encode()).hexdigest(),
        trained_at=now - timedelta(days=1),
        training_through=now - timedelta(days=2),
        registry=REGISTRY.fingerprint(),
        rights=(
            Rights(
                source=OPEN_RIGHTS,
                license="CC0-1.0",
                ongoing_training_and_use=True,
                expires_at=now + timedelta(hours=1) if expired else None,
            ),
        ),
        heads={
            target: Fitted(
                category=target,
                names=("home.matches_7",),
                centers=(0.0,),
                scales=(1.0,),
                weights=(0.04 if target == "home_goals" else -0.08,),
                missing=(0.0,),
                intercept=adjustment,
                penalty=0.12,
                league_offsets={},
            )
            for target, adjustment in (("home_goals", 0.4), ("away_goals", -0.3))
        },
        shares=(0.45, 0.45),
    )


def pairs(*, normal=True, start=BASE):
    true_rates = (2.1, 0.7)
    correct = Law(family="goals", rates=true_rates, shares=(0.45, 0.45)).project(REGISTRY)[1]
    poor = Law(family="goals", rates=(0.65, 2.6), shares=(0.2, 0.2)).project(REGISTRY)[1]
    rng = np.random.default_rng(23)
    result = []
    for i in range(280):
        when = start + timedelta(days=i % 40, hours=4)
        h, a = (int(value) for value in rng.poisson(true_rates))
        half = int(rng.binomial(h, 0.45)), int(rng.binomial(a, 0.45))
        result.append(
            Pair(
                f"synthetic-{i}",
                when.date(),
                "eng_pl" if i % 2 else "esp_ll",
                goal_outcome((h, a), half),
                correct if normal else poor,
                poor if normal else correct,
            )
        )
    return result


def save(db, value):
    ResearchStore.put(db, value.key(), ARTIFACT, value.model_dump(mode="json"), value.trained_at)
    ResearchStore.put(
        db,
        f"context-study:{value.dataset}",
        STUDY,
        {
            "artifact": value.key(),
            "weights": value.weight_hash(),
            "verified_ongoing_rights": OPEN_RIGHTS,
        },
        value.trained_at,
    )


def test_prospective_gates_require_more_than_accuracy():
    examples = pairs()
    assert assess("goals", examples[:20], 20, 1).status == "shadow"
    assert assess("goals", examples, 350, 1).status == "shadow"
    assert assess("goals", examples, 280, 1).status == "eligible"
    assert assess("goals", pairs(normal=False), 280, 1).status == "rejected"
    overconfident = [
        Pair(
            row.fixture,
            row.day,
            row.competition,
            row.actual,
            row.candidate | {"result": [0.9998, 0.0001, 0.0001]},
            row.champion,
        )
        for row in examples
    ]
    verdict = assess("goals", overconfident, 280, 1)
    assert (
        verdict.metrics["result"].candidate.accuracy > verdict.metrics["result"].champion.accuracy
    )
    assert "result:calibration_deterioration" in verdict.reasons
    assert assess("goals", pairs(normal=False), 280, 1, monitor=True).status == "rollback"
    malformed = [
        Pair(
            row.fixture,
            row.day,
            row.competition,
            row.actual,
            row.candidate | {"total_goals": [1.1, -0.1]},
            row.champion,
        )
        for row in examples
    ]
    assert "invalid_comparison_input" in assess("goals", malformed, 280, 1).reasons


def test_atomic_concurrent_activation_restart_and_corruption_fallback(service):
    sessions = service.sessions
    model = artifact()
    with sessions.begin() as db:
        save(db, model)
        assert enroll(db, artifact(expired=True), BASE, REGISTRY) is None
        cohort = enroll(db, model, BASE, REGISTRY)
        assert cohort
    run_id = uuid4()
    sample = pairs()

    def commit():
        with sessions.begin() as db:
            return finish(
                db, cohort, sample, len(sample), ("incumbent",), cohort.due, REGISTRY, run_id, {}
            )

    # The pointer write and notification both disappear if the worker dies before commit.
    with pytest.raises(RuntimeError, match="interrupted"):
        with sessions.begin() as db:
            assert finish(
                db, cohort, sample, len(sample), ("incumbent",), cohort.due, REGISTRY, run_id, {}
            )
            raise RuntimeError("interrupted")
    with sessions() as db:
        assert active(db, "goals", cohort.due) is None
        assert db.get(PlatformEventRow, "context-transition:goals:1") is None

    with ThreadPoolExecutor(max_workers=2) as executor:
        left = executor.submit(commit)
        right = executor.submit(commit)
        assert sum(result.result() is not None for result in (left, right)) == 1
    with sessions.begin() as db:
        state = active(db, "goals", cohort.due)
        assert state and state.current and state.current.artifact == model.key()
        assert state.current.weights == model.weight_hash()
        notification = db.get(PlatformEventRow, state.key())
        assert notification and notification.notify and notification.data["matches"] == len(sample)
        now = cohort.due + OBSERVATION + SETTLEMENT
        result = monitor(
            db, state, 0, pairs(normal=False, start=cohort.due), 280, now, REGISTRY, run_id
        )
        assert result and result.evaluation.status == "rollback"
        current = active(db, "goals", now)
        assert current and current.action == "rolled_back" and current.current is None
        assert fallback(db, state, now, REGISTRY, "duplicate", run_id) == current
        assert control(db, now, paused=True)
        assert stopped(db, now)
        assert control(db, now + timedelta(seconds=1), paused=False)


def test_daily_forecast_uses_activated_weights_without_rewriting_old_snapshot(service, monkeypatch):
    sessions = service.sessions
    repo = FootballRepository(sessions)
    football = FootballService(repo, Path("config/football/catalog.toml"))
    initial = artifact(BASE + timedelta(days=200))
    model = initial.model_copy(
        update={
            "heads": initial.heads
            | {"home_goals": initial.heads["home_goals"].model_copy(update={"intercept": 0.46})},
        }
    )
    run_time = BASE + timedelta(days=257)
    games = [
        fixture(i, home=home, away=away).model_copy(
            update={
                **set_time,
                "season": football.current,
            }
        )
        for i, home, away, set_time in [
            (-8, "Arsenal", "Chelsea", {}),
            (-7, "Arsenal", "Liverpool", {}),
            (-6, "Liverpool", "Chelsea", {}),
            (-5, "Tottenham", "Chelsea", {}),
        ]
    ]
    # Move these source observations to a synthetic period relative to the future match.
    for index, item in enumerate(games):
        stamp = run_time - timedelta(days=8 - index)
        games[index] = item.model_copy(
            update={
                "source_date": stamp.date(),
                "kickoff": stamp,
                "source": item.source.model_copy(
                    update={"retrieved_at": stamp + timedelta(hours=3)}
                ),
            }
        )
    target = fixture(status="scheduled", home="Arsenal", away="Chelsea").model_copy(
        update={
            "source_date": run_time.date(),
            "kickoff": run_time + timedelta(hours=4),
            "season": football.current,
            "source": games[0].source.model_copy(
                update={"retrieved_at": run_time - timedelta(hours=4)}
            ),
        }
    )
    # Avoid a second home-away match for the same club pairing in the same league season.
    games[0] = games[0].model_copy(update={"away": fixture(away="Newcastle").away})
    repo.ingest([*games, target])
    # Isolate the synthetic repository to this explicitly composed calendar.
    monkeypatch.setattr(football.research, "rows", lambda *_: {"eng_pl": [*games, target]})
    earlier_key = "test-context-original"
    football.daily_research.run(DailyInput(), run_time, preview_key=earlier_key)
    with sessions.begin() as db:
        original = db.get(ResearchRow, earlier_key).data
        save(db, model)
        cohort = enroll(db, model, BASE + timedelta(days=200), REGISTRY)
        assert cohort
    with sessions.begin() as db:
        assert finish(db, cohort, pairs(), 280, ("incumbent",), run_time, REGISTRY, None, {})
    key = "test-context-activated"
    football.daily_research.run(DailyInput(), run_time + timedelta(seconds=2), preview_key=key)
    with sessions.begin() as db:
        assert db.get(ResearchRow, earlier_key).data == original
        previous = DailyRun.model_validate(original)
        result = DailyRun.model_validate(db.get(ResearchRow, key).data)
        predicted = next(row for row in result.rows if row.fixture == identity(target))
        earlier = next(row for row in previous.rows if row.fixture == identity(target))
        assert predicted.context_models["goals"].ref.weights == model.weight_hash()
        assert predicted.comparison.challenger.identity.artifact == model.key()
        assert (
            predicted.comparison.challenger.probabilities["result"]
            != earlier.probabilities["result"]
        )
        assert db.scalar(
            select(PlatformEventRow).where(
                PlatformEventRow.kind == "football_model_lifecycle",
                PlatformEventRow.data["action"].astext == "activated",
            )
        )


def test_expired_permission_and_emergency_stop_reject_validated_candidate(service):
    now = BASE + timedelta(days=600)
    original = artifact(now)
    expired = artifact(now - timedelta(seconds=1), expired=True)
    expired = expired.model_copy(
        update={
            "rights": (
                expired.rights[0].model_copy(update={"expires_at": now - timedelta(seconds=1)}),
            )
        }
    )
    sessions = service.sessions
    with sessions.begin() as db:
        save(db, expired)
        assert verified(db, ModelRef.of(expired), now, REGISTRY, "goals") == (
            None,
            "unverified_or_expired_rights",
        )
        assert enroll(db, expired, now, REGISTRY) is None
        promoted = original.model_copy(
            update={
                "heads": original.heads
                | {
                    "home_goals": original.heads["home_goals"].model_copy(
                        update={"intercept": 0.51}
                    )
                },
            }
        )
        save(db, promoted)
        existing = active(db, "goals", now)
        cohort = enroll(db, promoted, now, REGISTRY)
        assert cohort
    with sessions.begin() as db:
        assert control(db, cohort.due, paused=True)
    sample = pairs(start=now)
    with sessions.begin() as db:
        reason = finish(
            db, cohort, sample, len(sample), ("incumbent",), cohort.due, REGISTRY, None, {}
        )
        assert reason and reason.evaluation.status == "rejected"
        assert reason.evaluation.reasons == ("emergency_promotion_stop",)
        assert active(db, "goals", cohort.due) == existing
        assert control(db, cohort.due + timedelta(seconds=1), paused=False)


def test_inventory_counts_prospective_records_without_an_incumbent_as_unpaired(service):
    when = BASE + timedelta(days=825)
    candidate = artifact(when)
    candidate = candidate.model_copy(
        update={
            "family": "fouls",
            "shares": (),
            "heads": {
                "fouls": candidate.heads["home_goals"].model_copy(update={"category": "fouls"})
            },
        }
    )
    with service.sessions.begin() as db:
        save(db, candidate)
        cohort = enroll(db, candidate, when, REGISTRY)
        assert cohort is not None
        ResearchStore.put(
            db,
            "legacy-synthetic-foul-probe",
            SHADOW,
            {
                "cohort": cohort.key(),
                "promotion_eligible": True,
                "champion": {},
            },
            when,
        )
        item = inventory(db, when)["families"]["fouls"]
        assert item["frozen"] == 1
        assert item["eligible_frozen"] == 0
        assert item["reason"] == "incomplete_active_comparator"
