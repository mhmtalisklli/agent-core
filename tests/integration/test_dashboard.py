from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from agentcore.communication.models import OperatorRow
from agentcore.contracts import StartRun
from agentcore.dashboard.read import ReadStore, reader
from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
from agentcore.domains.football.daily.evaluation import KIND, Outcome, Settlement
from agentcore.domains.football.daily.math import categories
from agentcore.domains.football.daily.outcomes import SettledForecast
from agentcore.domains.football.daily.service import DailyMatch, DailyRun
from agentcore.domains.football.repositories import FootballRepository, identity
from agentcore.domains.football.research.events import (
    REFERENCE,
    FixtureComparison,
    Registry,
    goal_forecast,
)
from agentcore.domains.football.research.features import FeatureState
from agentcore.domains.football.research.goal_audit import loss
from agentcore.domains.football.research.models import grid
from agentcore.domains.football.research.store import ResearchStore
from agentcore.domains.football.research.unified_lifecycle import PROSPECT
from agentcore.domains.football.research.unified_model import VERSION
from agentcore.domains.football.research.unified_study import ARTIFACT
from agentcore.domains.football.statpal_store import preserve
from agentcore.local.dashboard import app_for
from agentcore.platform.schedule import Schedule
from agentcore.platform.scheduler import Scheduler

pytestmark = pytest.mark.postgres
URL = "http://127.0.0.1:8000"
CLIENT = {"X-AgentCore-Client": "dashboard"}


def test_dashboard_shows_latest_eligible_joint_forecast_without_trial_evidence(settings, service):
    now = datetime.now(UTC)
    kickoff = now + timedelta(hours=3)
    stamp = uuid4().hex[:10]
    fixture = Fixture(
        competition="eng_pl",
        season="2026-27",
        home=Team(id=f"joint-home-{stamp}", name=f"Joint home {stamp}"),
        away=Team(id=f"joint-away-{stamp}", name="Joint away"),
        source_date=kickoff.date(),
        kickoff=kickoff,
        status="scheduled",
        source=SourceObservation(
            provider="synthetic", source_id=stamp, url="", retrieved_at=now - timedelta(minutes=30)
        ),
    )
    FootballRepository(service.sessions).ingest([fixture])
    key, artifact = identity(fixture), uuid4().hex
    expiry = now + timedelta(days=1)
    with service.sessions.begin() as db:
        preserve(
            db,
            artifact,
            artifact,
            ARTIFACT,
            None,
            now - timedelta(hours=1),
            expiry,
            {
                "report": {
                    "metrics": [
                        {
                            "arm": "joint_statpal",
                            "target": "result",
                            "competition": "all",
                            "samples": 45,
                            "log_loss": 1.02,
                        },
                    ]
                }
            },
        )
        for when, retain_until, start, probs in (
            (now - timedelta(minutes=6), expiry, kickoff, [0.4, 0.3, 0.3]),
            (now - timedelta(minutes=5), expiry, kickoff, [0.6, 0.2, 0.2]),
            (now - timedelta(minutes=4), now - timedelta(seconds=1), kickoff, [0.8, 0.1, 0.1]),
            (now - timedelta(minutes=3), expiry, kickoff + timedelta(hours=1), [0.2, 0.2, 0.6]),
        ):
            preserve(
                db,
                uuid4().hex,
                artifact,
                PROSPECT,
                fixture.competition,
                when,
                retain_until,
                {
                    "forecast": VERSION,
                    "fixture": key,
                    "kickoff": start.isoformat(),
                    "cutoff": when.isoformat(),
                    "private_sample": "withdrawn details",
                    "probabilities": {
                        "joint_statpal": {"result": probs, "corners": [0.0, 0.3, 0.7]}
                    },
                },
            )

    engine = reader(settings)
    try:
        app = app_for(
            settings.model_copy(update={"football_enabled": True}),
            service,
            None,
            lambda: {"execution_ready": True},
            ReadStore(engine),
            Path("frontend/dist"),
        )
        with TestClient(app, base_url=URL, client=("127.0.0.1", 50123)) as client:
            result = client.get(
                "/api/control/football/fixtures", headers=CLIENT, params={"view": "all", "q": stamp}
            )
            assert result.status_code == 200
            row = result.json()["items"][0]
            assert row["id"] == key
            assert row["unified"]["probabilities"] == [0.6, 0.2, 0.2]
            detail = client.get(f"/api/control/football/fixtures/{key}", headers=CLIENT)
            assert detail.status_code == 200
            assert "withdrawn details" not in detail.text
            actual = detail.json()["unified"]
            assert actual["upcoming"] is True
            measurements = actual["measurements"]
            outcomes = {item["event"]: item for item in measurements["outputs"]}
            assert outcomes["result"]["status"] == "shadow"
            assert outcomes["result"]["history"]["samples"] == 45
            assert outcomes["corners"]["expected"] == pytest.approx(1.7)
            assert measurements["missing"]["shots"] == "category_not_recorded"
    finally:
        engine.dispose()


def test_loopback_control_reuses_owner_scope_and_service_transitions(settings, service):
    role = uuid4()
    task = service.submit(
        StartRun(
            workflow_id="deterministic", input={"values": [2, 4]}, idempotency_key=str(uuid4())
        ),
        owner_id=role,
    )
    with service.sessions.begin() as db:
        db.add(
            OperatorRow(
                id=role,
                display_name="Dashboard test",
                active=True,
                capabilities=["status", "runs", "submit", "cancel"],
                workflows=["deterministic"],
            )
        )
    plan = Schedule(
        id="dashboard_unit_plan",
        workflow="deterministic",
        input={"values": [2, 4]},
        manual_only=True,
    )
    scheduler = Scheduler(service, {plan.id: plan}, lambda: role)
    engine = reader(settings)
    store = ReadStore(engine)
    app = app_for(
        settings,
        service,
        scheduler,
        lambda: {"execution_ready": True},
        store,
        Path("frontend/dist"),
    )
    try:
        with TestClient(app, base_url=URL, client=("127.0.0.1", 50123)) as client:
            assert client.get("/api/control/tasks").status_code == 403
            assert (
                client.get(
                    "/api/control/tasks", headers=CLIENT | {"Host": "other.test:8000"}
                ).status_code
                == 403
            )
            assert (
                client.get(
                    "/api/control/tasks", headers=CLIENT | {"Origin": "http://localhost:8123"}
                ).status_code
                == 403
            )
            result = client.get(
                "/api/control/tasks", headers=CLIENT, params={"q": str(task.id), "size": 1}
            )
            assert result.json()["total"] == 1
            assert result.json()["items"][0]["id"] == str(task.id)
            assert result.headers["Cache-Control"] == "no-store"
            request = {
                "operation": "cancel",
                "target": str(task.id),
                "request_id": str(uuid4()),
                "confirm": True,
            }
            assert (
                client.post("/api/control/actions", json=request, headers=CLIENT).status_code == 403
            )
            origin = CLIENT | {"Origin": URL}
            assert (
                client.post("/api/control/actions", json=request, headers=origin).status_code == 401
            )
            authorized = origin | {
                "Authorization": f"Bearer {settings.operator_token.get_secret_value()}"
            }
            assert (
                client.post("/api/control/actions", json=request, headers=authorized).status_code
                == 200
            )
            assert service.get(task.id).status == "cancelled"
            assert (
                client.post(
                    "/api/control/actions",
                    json=request | {"operation": "pause", "target": plan.id},
                    headers=authorized,
                ).status_code
                == 200
            )
            assert client.get("/api/control/schedules", headers=CLIENT).json()[0]["paused"] is True
        with pytest.raises(DBAPIError, match="read-only"):
            with store.snapshot() as db:
                db.execute(text("UPDATE workflow_runs SET status = status WHERE false"))
    finally:
        engine.dispose()


def test_dashboard_reads_artifact_without_exposing_full_matrix_or_runtime_files(settings, service):
    settings = settings.model_copy(update={"football_enabled": True})
    key = f"factor-accountability:test-{uuid4().hex}"
    with service.sessions.begin() as db:
        ResearchStore.put(
            db,
            key,
            "factor_accountability",
            {
                "factors": [
                    {
                        "id": "venue_attack_defence",
                        "definition": "test definition",
                        "source": "canonical",
                    }
                ],
                "targets": {
                    "home_goals": {
                        "adaptive": {
                            "registered_groups": 1,
                            "consumed_groups": 1,
                            "available_groups": 1,
                            "numeric_columns": 2,
                            "factors": {
                                "venue_attack_defence": {
                                    "available": True,
                                    "consumed": True,
                                    "columns": {
                                        "home.goal": {
                                            "learned": True,
                                            "historical_observations": 42,
                                        }
                                    },
                                }
                            },
                        }
                    }
                },
            },
            datetime.now(UTC),
        )
    engine = reader(settings)
    app = app_for(settings, service, None, lambda: {}, ReadStore(engine), Path("frontend/dist"))
    try:
        with TestClient(app, base_url=URL, client=("127.0.0.1", 50123), headers=CLIENT) as client:
            learning = client.get("/api/control/football/learning", headers=CLIENT)
            assert learning.status_code == 200
            assert {"analyses", "completed", "pending", "jobs", "models"} <= learning.json().keys()
            usage = client.get("/api/control/efficiency", headers=CLIENT)
            assert usage.status_code == 200
            assert usage.json()["premium"]["premium_enabled"] is False
            endpoint = "/api/control/football/factors"
            summary = client.get(endpoint, params={"model": key, "size": 1})
            assert summary.status_code == 200
            assert summary.json()["targets"]["home_goals"]["numeric_columns"] == 2
            assert summary.json()["page"]["items"][0]["observed"] == 42
            details = client.get(f"{endpoint}/venue_attack_defence", params={"model": key})
            assert details.json()["measurements"]["home_goals"]["columns"]["home.goal"]["learned"]
            assert client.get("/.agentcore/runtime.env").status_code == 404
    finally:
        engine.dispose()


@pytest.mark.parametrize("paired", [False, True])
def test_dashboard_preserves_the_settled_forecast_and_exposes_its_distributions(
    settings, service, paired
):
    settings = settings.model_copy(update={"football_enabled": True})
    now = datetime.now(UTC)
    kickoff = now - timedelta(hours=3)
    tag = uuid4().hex
    fixture = Fixture(
        competition="eng_pl",
        season="2026-27",
        home=Team(id=tag, name=f"Dashboard Home {tag}"),
        away=Team(id=f"away-{tag}", name="Dashboard Away"),
        source_date=kickoff.date(),
        kickoff=kickoff,
        status="finished",
        result=MatchResult(home=1, away=2, regulation=(1, 2), half_time=(0, 1)),
        source=SourceObservation(
            provider="football_data",
            source_id=tag,
            url="https://example.test/fixture",
            retrieved_at=now,
        ),
    )
    FootballRepository(service.sessions).ingest([fixture])
    key = identity(fixture)
    registry = Registry(thresholds={"total_goals": (2, 3)})
    reference_values = categories(grid(2.2, 0.8))

    def save(version, start, challenger_rates=None):
        comparison = None
        if challenger_rates:
            challenger = goal_forecast(
                REFERENCE.model_copy(update={"name": "adaptive", "version": version}),
                start,
                challenger_rates,
                registry,
                status="research",
            )
            comparison = FixtureComparison(
                reference=goal_forecast(REFERENCE, start, (2.2, 0.8), registry),
                challenger=challenger,
            )
        created = start + timedelta(minutes=5)
        record = f"dashboard-test:{tag}:{version}"
        run = DailyRun(
            day=start.date(),
            start=start,
            end=kickoff + timedelta(hours=4),
            created_at=created,
            rows=[
                DailyMatch(
                    fixture=key,
                    opposition=(fixture.home.name, fixture.away.name),
                    competition=fixture.competition,
                    kickoff=kickoff,
                    source="known-schedule",
                    observed_at=start,
                    snapshot=FeatureState().feature(fixture, start, "prospective"),
                    factors=[],
                    synthesis=[],
                    probabilities=reference_values,
                    abstention=None,
                    comparison=comparison,
                )
            ],
            counts={"eng_pl": 1},
        )
        with service.sessions.begin() as db:
            ResearchStore.put(db, record, "daily_football", run.model_dump(mode="json"), created)
            ResearchStore.put(
                db,
                f"{record}:audit",
                "daily_audit",
                {"record_key": record, "passed": [key], "flags": {}},
                created,
            )
        return record, created, comparison

    original, timestamp, comparison = save(
        "original", kickoff - timedelta(hours=2), (1.8, 1.2) if paired else None
    )
    later, _, _ = save("later", kickoff - timedelta(hours=1), (0.8, 2.2))
    with service.sessions.begin() as db:
        settlement = SettledForecast(
            fixture=key,
            competition="eng_pl",
            forecast=original,
            forecast_at=timestamp,
            kickoff=kickoff,
            score=(1, 2),
            half_time=(0, 1),
            model="daily-goal-grid-v1",
            source=fixture.source,
        )
        ResearchStore.put(
            db, f"outcome:{tag}", "daily_outcome", settlement.model_dump(mode="json"), now
        )
        reviewed = Settlement(
            fixture=key,
            competition="eng_pl",
            forecast=original,
            forecast_at=timestamp,
            cutoff=timestamp - timedelta(minutes=5),
            kickoff=kickoff,
            outcome=Outcome(
                score=(1, 2),
                first_half=(0, 1),
                counts={"corners": 11},
                state="settled",
                statistics_at=now,
            ),
            evaluations=[],
        )
        ResearchStore.put(
            db, f"dashboard-verified:{tag}", KIND, reviewed.model_dump(mode="json"), now
        )

    engine = reader(settings)
    app = app_for(settings, service, None, lambda: {}, ReadStore(engine), Path("frontend/dist"))
    try:
        with TestClient(app, base_url=URL, client=("127.0.0.1", 50123), headers=CLIENT) as client:
            endpoint = "/api/control/football/fixtures"
            filters = {"view": "all", "q": tag}
            listing = client.get(endpoint, params=filters).raise_for_status().json()
            assert listing["total"] == 1
            row = listing["items"][0]
            assert row["record"] == row["original_record"] == original
            assert row["settled_score"] == [1, 2]
            assert row["probabilities"] == (
                comparison.challenger.probabilities["result"]
                if comparison
                else reference_values["result"]
            )
            assert row["expected_home_goals"] > row["expected_away_goals"]
            assert 0 < row["both_score"] < 1
            assert row["result_evaluation"]["correct"] is False
            board = row["board"]
            assert row["frozen_record"] == original
            assert "canonical" not in row and "score_conflict" not in row
            assert board["result_probabilities"] == row["probabilities"]
            assert board["score"] == [1, 2] and board["half_time"] == [0, 1]
            assert board["actual_result"] == 2 and board["result_correct"] is False
            assert [
                (item["key"], item["actual"], item["mark"]) for item in board["categories"]
            ] == [
                ("both_score", 1, "yes"),
                ("over_2_5", 3, "yes"),
                ("over_3_5", 3, "no"),
                ("corners", 11, None),
                ("yellow_cards", None, None),
            ]
            assert (board["positive_realized"], board["positive_eligible"]) == (2, 3)
            assert board["count_eligible"] == 0
            assert client.get(endpoint, params=filters | {"model": "later"}).json()["total"] == 0
            detail = client.get(f"{endpoint}/{key}").raise_for_status().json()
            assert detail["original"]["record"] == detail["display_record"] == original
            assert detail["settled"]["forecast"] == original
            assert [entry["record"] for entry in detail["snapshots"]] == [original, later]
            measurements = (
                client.get(f"{endpoint}/{key}/research/{original}").raise_for_status().json()
            )
            result = next(item for item in measurements["outputs"] if item["event"] == "result")
            assert result["probabilities"] == row["probabilities"]
            assert result["lane"] == ("adaptive" if paired else "reference")
            assert result["history"]["reason"] == "no_bound_artifact"
            assert measurements["missing"]["corners"] == "not_in_original_snapshot"
            assert client.get(f"{endpoint}/wrong-fixture/research/{original}").status_code == 404
            entries = {entry["event"]: entry for entry in detail["evaluations"]}
            assert entries["result"]["actual"] == 2
            assert entries["result"]["reference"]["loss"] == pytest.approx(
                loss(reference_values["result"], 2)
            )
            assert (entries["result"]["adaptive"] is not None) == paired
            assert entries["both_score"]["actual"] == 1
            assert entries["total_goals"]["actual"] == 3
            if paired:
                assert entries["at_least_3_goals"]["actual"] == 1
                assert entries["scoreline"]["actual"] == 15
    finally:
        engine.dispose()
