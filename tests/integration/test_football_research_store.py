from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy.orm import sessionmaker

from agentcore.domains.football.research.inventory import FACTORS
from agentcore.domains.football.research.store import ResearchRow, ResearchStore

pytestmark = pytest.mark.postgres


def test_research_is_append_only_across_instances(service):
    key = f"test:{uuid4()}"
    now = datetime.now(UTC)
    with service.sessions.begin() as db:
        ResearchStore.put(db, key, "test", {"revision": 1}, now)
        ResearchStore.put(db, key, "test", {"revision": 2}, now)
    with sessionmaker(service.sessions.kw["bind"])() as db:
        assert db.get(ResearchRow, key).data == {"revision": 1}


def test_registered_factor_is_time_scoped_and_review_uses_methods_only(service):
    from datetime import timedelta
    from types import SimpleNamespace

    from sqlalchemy import select

    from agentcore.domains.football.daily.reasoning import (
        Case,
        Fact,
        diagnostic,
        experiment_support,
    )
    from agentcore.domains.football.daily.research_queue import enqueue_discovery
    from agentcore.domains.football.research.factor_discovery import validated_factors
    from agentcore.domains.football.research.factor_registry import DiscoveredFactor

    when = datetime.now(UTC)
    key = f"factor-discovery:{uuid4().hex}"
    candidate = DiscoveredFactor(
        operation="conditional",
        left=f"home.shots_{uuid4().hex}",
        right="away.xg",
        threshold=0.839,
        competitions=("eng_pl",),
        targets=("corners",),
    )
    alternative = DiscoveredFactor(operation="nonlinear", left="home.shots", right="home.shots")
    decision = {
        "calculation": candidate.model_dump(mode="json"),
        "decision": "supported",
        "coefficient": 0.423,
    }
    evidence = {
        "run": key,
        "registered": [candidate.model_dump(mode="json")],
        "evaluated": {f"corners:{candidate.identifier}": decision},
        "screened": {
            f"corners:{alternative.identifier}": {
                "calculation": alternative.model_dump(mode="json"),
                "status": "screened_only",
            },
        },
    }
    with service.sessions.begin() as db:
        ResearchStore.put(db, key, "factor_discovery", evidence, when)
        enqueue_discovery(db, evidence, when)
        enqueue_discovery(db, evidence, when)
        assert candidate not in validated_factors(db, when - timedelta(microseconds=1))
        assert candidate in validated_factors(db, when)
        job = db.scalars(
            select(ResearchRow).where(ResearchRow.data["archive_record"].astext == key)
        ).one()
        fact = job.data["fact"]
    first = f"discovery_{candidate.identifier}"
    second = f"discovery_{alternative.identifier}"
    assert fact["tests"][first]["calculation"] == {
        "operation": "conditional",
        "left": candidate.left,
        "right": "away.xg",
    }
    findings = diagnostic(
        {"test": first, "alternative_test": second}, Case(1, "corners", (Fact(fact),))
    ).findings
    assert (
        experiment_support(
            SimpleNamespace(repository=SimpleNamespace(sessions=service.sessions)),
            when,
            findings,
            comparison_record=key,
        )["1"]["test"]
        == decision
    )


def test_earlier_legacy_audit_corrects_the_settlement_link_once(service):
    from datetime import timedelta
    from types import SimpleNamespace
    from uuid import UUID

    from sqlalchemy import select

    from agentcore.communication.models import (
        AccountRow,
        ConversationRow,
        DeliveryRow,
        MessageRow,
        OperatorRow,
    )
    from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
    from agentcore.domains.football.daily.count_lifecycle import CountForecast
    from agentcore.domains.football.daily.evaluation import Settlement, current_evaluations
    from agentcore.domains.football.daily.forecast_reports import available_reports
    from agentcore.domains.football.daily.learning_feedback import latest_feedback
    from agentcore.domains.football.daily.math import categories
    from agentcore.domains.football.daily.outcomes import official_settlements, record_settlements
    from agentcore.domains.football.daily.service import DailyMatch, DailyRun
    from agentcore.domains.football.pitch_bulk import outcome_retries, record
    from agentcore.domains.football.repositories import FootballRepository, identity
    from agentcore.domains.football.research.features import FeatureState
    from agentcore.domains.football.research.models import grid
    from agentcore.persistence.models import AttemptRow, RunRow

    repository = FootballRepository(service.sessions)
    football = SimpleNamespace(repository=repository, enabled=("eng_pl",))
    now = datetime.now(UTC)
    kickoff = now - timedelta(hours=3)
    item = Fixture(
        competition="eng_pl",
        season="2026-27",
        home=Team(id=uuid4().hex, name="Home"),
        away=Team(id=uuid4().hex, name="Away"),
        source_date=kickoff.date(),
        kickoff=kickoff,
        status="finished",
        result=MatchResult(home=2, away=1, regulation=(2, 1)),
        source=SourceObservation(
            provider="football_data",
            source_id="verified-result",
            url="https://example.test",
            retrieved_at=now - timedelta(minutes=1),
        ),
    )
    repository.ingest([item])
    fixture = identity(item)

    def save(hours_before, *, linked, valid):
        start = kickoff - timedelta(hours=hours_before)
        run_id = uuid4()
        key = f"daily-preview:{run_id}"
        match = DailyMatch(
            fixture=fixture,
            opposition=("Home", "Away"),
            competition=item.competition,
            kickoff=kickoff,
            source="verified-schedule",
            observed_at=start,
            snapshot=FeatureState().feature(item, start, "prospective"),
            factors=[],
            synthesis=[],
            probabilities=categories(grid(1.5, 1.0)),
            abstention=None,
            count_forecasts=[
                CountForecast(candidate="saved-count-v1", category="corners", mean=8, baseline=9)
            ],
        )
        research = DailyRun(
            day=start.date(),
            start=start,
            end=start + timedelta(days=1),
            created_at=start,
            rows=[match],
            counts={item.competition: 1},
            mode="prospective_test",
        )
        with service.sessions.begin() as db:
            ResearchStore.put(
                db, key, "daily_prospective_test", research.model_dump(mode="json"), start
            )
            if linked:
                audit = {"record_key": key, "passed": [fixture], "flags": {}}
            else:
                db.add(
                    RunRow(
                        id=run_id,
                        correlation_id=uuid4(),
                        workflow_id="football_prospective_test",
                        workflow_version="1",
                        agent_definitions=[],
                        status="succeeded",
                        input={},
                        output={"lines": ["Denetlenen 1 · karantina 0"]},
                        idempotency_key=key,
                        created_at=start,
                        updated_at=start + timedelta(seconds=5),
                    )
                )
                db.flush()
                db.add(
                    AttemptRow(
                        run_id=run_id,
                        agent_id="football_daily_verification",
                        node_id="audit",
                        attempt=1,
                        status="succeeded",
                        started_at=start + timedelta(seconds=1),
                        finished_at=start + timedelta(seconds=3),
                    )
                )
                audit = {"day": research.day.isoformat(), "mode": research.mode, "flags": {}}
            audit_at = start + timedelta(seconds=2 if valid else 10)
            ResearchStore.put(db, f"audit:{run_id}", "daily_audit", audit, audit_at)
        return key

    later = save(1, linked=True, valid=True)
    with service.sessions.begin() as db:
        account, owner, conversation, message = (uuid4() for _ in range(4))
        delivery_run = UUID(later.removeprefix("daily-preview:"))
        db.add_all(
            [
                AccountRow(id=account, provider="telegram", external_id=account.hex),
                OperatorRow(
                    id=owner, display_name="Test", capabilities=[], workflows=[], active=True
                ),
                RunRow(
                    id=delivery_run,
                    correlation_id=uuid4(),
                    owner_id=owner,
                    workflow_id="football_prospective_test",
                    workflow_version="1",
                    agent_definitions=[],
                    status="succeeded",
                    input={},
                    output={"forecast_record": later},
                    idempotency_key=later,
                    created_at=kickoff - timedelta(hours=1),
                    updated_at=kickoff - timedelta(minutes=58),
                ),
            ]
        )
        db.flush()
        db.add(
            ConversationRow(
                id=conversation,
                account_id=account,
                operator_id=owner,
                sender_id=owner.hex,
                recipient_id=owner.hex,
                created_at=kickoff - timedelta(hours=2),
            )
        )
        db.flush()
        queued = kickoff - timedelta(minutes=55)
        delivered = queued + timedelta(seconds=4)
        db.add(
            MessageRow(
                id=message,
                account_id=account,
                conversation_id=conversation,
                correlation_id=uuid4(),
                run_id=delivery_run,
                direction="outbound",
                status="sent",
                dedup_key=message.hex,
                external_delivery_id="verified-telegram-receipt",
                content={"text": "Test raporu\nHome – Away"},
                priority=10,
                attempts=1,
                retry_at=queued,
                created_at=queued,
            )
        )
        db.flush()
        db.add(
            DeliveryRow(
                message_id=message,
                number=1,
                started_at=queued,
                finished_at=delivered,
                outcome="accepted",
            )
        )
        pitch_id = f"m_{uuid4().hex[:6]}"
        record(
            db,
            f"pitch-list:test:{pitch_id}",
            "pitch_listing",
            {
                "competition": item.competition,
                "season": item.season,
                "fixtures": [],
                "mapping": {pitch_id: {"status": "matched", "canonical": fixture}},
            },
            kickoff - timedelta(hours=2),
        )
        stats = {
            "competition": item.competition,
            "season": item.season,
            "match": pitch_id,
            "field": "stats",
            "status": "observed",
            "fixture_state": kickoff.isoformat(),
            "data": {
                "periods": [
                    {
                        "period": "All",
                        "groups": [{"items": [{"key": "corners", "home": 6, "away": 5}]}],
                    },
                ]
            },
        }
        record(db, f"stats:{pitch_id}", "pitch_detail", stats | {"phase": "pre_match"}, now)

    assert record_settlements(football, now)["production"] == 1
    with service.sessions() as db:
        pending = next(iter(current_evaluations(db, fixture=fixture, forecast=later)))
        pending_key = pending.key
        assert (
            next(item for item in pending.data["evaluations"] if item["lane"] == "candidate")[
                "reason"
            ]
            == "statistics_pending"
        )
        report = available_reports(db, fixture=fixture)[0]
        assert (report.forecast, report.fixtures, report.delivered_at) == (
            later,
            [fixture],
            delivered,
        )
    save(3, linked=False, valid=False)
    earlier = save(2, linked=False, valid=True)
    assert record_settlements(football, now)["corrected_forecast_link"] == 1
    assert not any(record_settlements(football, now).values())
    delayed = now + timedelta(minutes=10)
    with service.sessions.begin() as db:
        record(db, f"stats:{pitch_id}", "pitch_detail", stats | {"phase": "post_match"}, delayed)
        record(
            db,
            f"stats:{pitch_id}",
            "pitch_detail",
            stats | {"phase": "post_match", "data": None, "status": "unavailable"},
            delayed + timedelta(minutes=1),
        )
    checked = delayed + timedelta(minutes=2)
    assert record_settlements(football, checked)["snapshots"] == 2
    assert not any(record_settlements(football, checked).values())
    with service.sessions() as db:
        assert db.get(ResearchRow, f"settled-forecast:{fixture}").data["forecast"] == later
        assert official_settlements(db, now)[fixture].forecast == earlier
        revisions = list(current_evaluations(db, fixture=fixture))
        assert {row.data["forecast"] for row in revisions} == {earlier, later}
        for row in revisions:
            saved = Settlement.model_validate(row.data)
            target = next(
                value
                for value in saved.evaluations
                if value.lane == "candidate" and value.event == "corners"
            )
            assert (target.state, target.observed, target.expected, target.error) == (
                "settled",
                11,
                8,
                -3,
            )
        assert db.get(ResearchRow, pending_key).data["outcome"]["counts"] == {}
        feedback = latest_feedback(db, checked)
        group = next(
            part
            for part in feedback.data["groups"]
            if part["event"] == "corners"
            and part["model"] == "saved-count-v1"
            and part["competition"] == item.competition
        )
        assert group["metrics"]["count"] == 1 and group["metrics"]["mae"] == 3
        assert group["signals"] == []
        assert (
            db.scalars(
                select(ResearchRow).where(ResearchRow.data["supersedes"].astext == pending_key)
            )
            .one()
            .data["forecast"]
            == later
        )
    work = ("eng_pl", item.season, pitch_id, kickoff.isoformat(), "finished")
    retry = (*work[:4], "stats")
    future = checked + timedelta(hours=2)
    assert outcome_retries(football, [work], {pitch_id: fixture}, checked) == []
    assert outcome_retries(football, [work], {pitch_id: fixture}, future) == [retry]
    with service.sessions.begin() as db:
        record(
            db,
            f"pitch-outcome-retry:{pitch_id}:stats",
            "pitch_outcome_retry",
            {"match": pitch_id, "field": "stats"},
            future,
        )
    assert outcome_retries(football, [work], {pitch_id: fixture}, future) == []


def test_persistent_errors_prioritize_existing_queue_without_exporting_metrics(service):
    from sqlalchemy import select

    from agentcore.domains.football.daily.learning_feedback import KIND as FEEDBACK_KIND
    from agentcore.domains.football.daily.research_queue import enqueue_feedback

    now = datetime.now(UTC)
    dataset = f"factor-challenger:{uuid4().hex}"
    key = f"feedback:{uuid4().hex}"
    group = {
        "model": dataset,
        "event": "corners",
        "family": "corners",
        "competition": "eng_pl",
        "lane": "count",
        "signals": ["count_bias"],
        "metrics": {"count": 24, "bias": 5.99123},
    }
    with service.sessions.begin() as db:
        ResearchStore.put(db, key, FEEDBACK_KIND, {"groups": [group]}, now)
        enqueue_feedback(db, now)
        enqueue_feedback(db, now)
        job = db.scalars(
            select(ResearchRow).where(ResearchRow.data["feedback_record"].astext == key)
        ).one()
        assert job.data["priority"] == -1 and job.data["archive_record"] == dataset
        assert job.data["fact"]["categories"] == ["corners"]
        assert "5.99123" not in str(job.data["fact"]) and "eng_pl" not in str(job.data["fact"])


@pytest.mark.anyio
async def test_prospective_probabilities_with_persisted_evidence(service):
    from datetime import timedelta

    from sqlalchemy import select

    from agentcore.contracts import AgentContext
    from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
    from agentcore.domains.football.repositories import FootballRepository, identity
    from agentcore.domains.football.research.service import Prediction, Request, Research

    repository = FootballRepository(service.sessions)
    competition = f"test_{uuid4().hex[:20]}"
    research = Research(repository, (competition,))
    now = datetime.now(UTC)
    context = AgentContext(
        run_id=uuid4(),
        correlation_id=uuid4(),
        permissions=frozenset({"football:research", "football:prediction"}),
    )

    def game(home, away, day, result=None):
        kickoff = now + timedelta(days=day)
        return Fixture(
            competition=competition,
            season="2026-27",
            home=Team(id=home, name=home),
            away=Team(id=away, name=away),
            source_date=kickoff.date(),
            kickoff=kickoff,
            result=result,
            status="finished" if result else "scheduled",
            source=SourceObservation(
                provider="openfootball",
                source_id=f"{home}:{away}",
                url="https://example.test",
                retrieved_at=now - timedelta(minutes=5),
            ),
        )

    dominant = MatchResult(home=5, away=0)
    upcoming = game("a", "b", 2)
    repository.ingest(
        [
            game("a", "c", -5, dominant),
            game("a", "d", -4, dominant),
            game("e", "b", -6, dominant),
            game("f", "b", -3, dominant),
            upcoming,
        ]
    )
    first = await research.forecast(context, Request())
    assert first.coverage[competition] == 1
    second = await research.forecast(context, Request())
    assert second.coverage[competition] == 0
    with service.sessions() as db:
        written = db.scalars(
            select(ResearchRow).where(
                ResearchRow.kind == "prediction",
                ResearchRow.data["fixture"].astext == identity(upcoming),
            )
        ).all()
        forecast = Prediction.model_validate(written[0].data)
        assert len(written) == 1 and forecast.probability is not None
        assert sum(forecast.probability) == pytest.approx(1)
        assert forecast.created_at < upcoming.kickoff
    assert (await research.features(context, Request())).coverage[competition] == 4
    measured = await research.backtest(context, Request())
    assert measured.results[0].reason == "insufficient_chronological_support"
    assert (await research.ensemble(context, Request())).lines
    assert (
        "sentetik ileri tarihli özellik reddedildi"
        in (await research.audit(context, Request())).lines
    )


@pytest.mark.anyio
async def test_data_research_persists_squad_coverage_and_stable_fingerprint(service, monkeypatch):
    from pathlib import Path

    from agentcore.contracts import AgentContext
    from agentcore.domains.football.contracts import FootballInput
    from agentcore.domains.football.data_research import DataResearch
    from agentcore.domains.football.repositories import FootballRepository
    from agentcore.domains.football.services import FootballService
    from agentcore.domains.football.supplemental import football_data_squads

    async def catalog(self, provider, path):
        return "verified", ["synthetic:2026"], {}

    monkeypatch.setattr(DataResearch, "discover", catalog)
    football = FootballService(
        FootballRepository(service.sessions), Path("config/football/catalog.toml")
    )
    now = datetime.now(UTC)
    squad = football_data_squads(
        {
            "teams": [{"id": 123, "name": "Synthetic", "squad": [{"id": 456, "name": "Player"}]}],
            "count": 1,
            "season": {"startDate": "2026-08-01"},
        },
        "eng_pl",
        "2026-27",
        "https://example.test",
    )
    with service.sessions.begin() as db:
        ResearchStore.put(
            db, f"squads:test:{uuid4()}", "squad_snapshot", squad.model_dump(mode="json"), now
        )
    context = AgentContext(
        run_id=uuid4(),
        correlation_id=uuid4(),
        permissions=frozenset(
            {
                "football:data-research",
            }
        ),
    )
    first = await football.data_research.run(context, FootballInput())
    second = await football.data_research.run(context, FootballInput())
    assert set(first.coverage) == set(football.enabled)
    assert first.fingerprint == second.fingerprint
    rows = ResearchStore(service.sessions).latest("coverage_matrix")[0]["rows"]
    provider = next(
        row
        for row in rows
        if row["competition"] == "eng_pl"
        and row["season"] == "2026-27"
        and row["provider"] == "football_data"
    )
    assert provider["fields"]["players"] == 1
    assert provider["fields"]["injuries"] is None
    assert provider["quality"] == "observed"


@pytest.mark.anyio
async def test_pitch_checkpoint_and_point_in_time_read(service):
    from datetime import timedelta
    from pathlib import Path

    from agentcore.domains.football.pitch_bulk import (
        collect,
        coverage,
        detail_metadata,
        match_evidence,
        record,
    )
    from agentcore.domains.football.repositories import FootballRepository
    from agentcore.domains.football.research.inventory import inventory
    from agentcore.domains.football.services import FootballService

    football = FootballService(
        FootballRepository(service.sessions), Path("config/football/catalog.toml")
    )
    match = "m_" + uuid4().hex[:6]
    canonical = uuid4().hex * 2
    now = datetime.now(UTC)
    listing = {
        "competition": "test",
        "season": football.current,
        "fixtures": [{"id": match, "status": "finished", "time_utc": now.isoformat()}],
        "mapping": {match: {"status": "matched", "canonical": canonical}},
    }
    snapshots = {("test", football.current): listing}
    with service.sessions.begin() as db:
        record(db, f"pitch-list:test:{match}", "pitch_listing", listing, now)

    class Adapter:
        attempts = 0
        stop_reason = None

        async def read(self, path, params):
            self.attempts += 1
            return {"match_id": match, "test_path": path}

    first = Adapter()
    await collect(football, first, snapshots, 1)
    second = Adapter()
    await collect(football, second, snapshots, 1)
    assert match_evidence(football, canonical, now - timedelta(seconds=1)) == {}
    data = match_evidence(football, canonical, datetime.now(UTC))
    assert set(data) == {"stats", "players"}
    assert data["stats"]["publication_at"] is None
    assert data["stats"]["available_at"]
    assert data["stats"]["phase"] == "post_match"
    with service.sessions.begin() as db:
        base = {
            "competition": "test",
            "season": football.current,
            "match": match,
            "fixture_state": "finished",
            "status": "observed",
        }
        record(
            db,
            f"pitch-detail:{match}:shots",
            "pitch_detail",
            base
            | {
                "field": "shots",
                "data": {"periods": [{"shots": [{"expected_goals": 0.0}]}]},
            },
            now,
        )
        record(
            db,
            f"pitch-detail:{match}:lineups",
            "pitch_detail",
            base
            | {
                "field": "lineups",
                "data": {
                    "confirmed": {
                        "home": {"starters": list(range(11))},
                        "away": {"starters": list(range(11))},
                    }
                },
            },
            now,
        )
    meta = {
        item["field"]: item
        for item in detail_metadata(football, include_time=True)
        if item["match"] == match
    }
    assert meta["shots"]["has_xg"] is True and meta["shots"]["created_at"] == now
    assert meta["lineups"]["confirmed_lineup"] is True and meta["lineups"]["has_xg"] is False
    assert all("data" not in row for row in meta.values())
    scope = coverage(football, snapshots)["scopes"][f"test:{football.current}"]
    assert scope["details"]["xg"] >= 1
    report = inventory(football, {}, datetime.now(UTC))
    audit_scope = report["competition_seasons"][f"test:{football.current}"]
    assert audit_scope["pitch"]["source"]["shot_xg"] >= 1
    assert "canonical_finished" not in audit_scope["pitch"]


def test_cloud_research_uses_a_single_eligible_club_without_exporting_restricted_scores(service):
    from datetime import timedelta
    from types import SimpleNamespace

    from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
    from agentcore.domains.football.daily.reasoning import public_cases
    from agentcore.domains.football.repositories import FootballRepository
    from agentcore.domains.football.research.service import Research

    repository = FootballRepository(service.sessions)
    cutoff = datetime.now(UTC)
    token = uuid4().hex
    club = Team(id=token, name=f"Synthetic club {token}")
    opponent = f"Unshared opponent {uuid4().hex}"
    original = SourceObservation(
        provider="openfootball",
        source_id="public-league",
        url="https://raw.githubusercontent.com/openfootball/football.json/master/test.json",
        retrieved_at=cutoff - timedelta(hours=1),
    )
    records = []
    for index in range(4):
        kickoff = cutoff - timedelta(days=index + 2)
        records.append(
            Fixture(
                competition="eng_pl",
                season="2025-26",
                home=club,
                away=Team(id=uuid4().hex, name=f"Past opponent {index}"),
                status="finished",
                source_date=kickoff.date(),
                kickoff=kickoff,
                source=original,
                result=MatchResult(home=2 if index < 2 else 9, away=0),
                field_sources={"result": original.model_copy(update={"provider": "pitchapi"})}
                if index == 2
                else {},
                corroboration=(
                    original.model_copy(update={"provider": "football_data"})
                    if index == 3
                    else None
                ),
            )
        )
    repository.ingest(records)
    run = SimpleNamespace(
        start=cutoff,
        rows=[
            SimpleNamespace(
                fixture="restricted-fixture-key",
                opposition=(club.name, opponent),
                competition="uefa_cl",
            )
        ],
    )
    cases = public_cases(run, Research(repository, ("eng_pl", "uefa_cl")))
    assert len(cases) == 1 and len(cases[0].facts) == 2
    assert all(fact.evidence["scores_for_against"] == [[2, 0], [2, 0]] for fact in cases[0].facts)
    assert club.name not in str(cases[0].packet()) and "restricted-fixture-key" not in str(
        cases[0].packet()
    )


def test_daily_cutoff_is_repeatable_even_after_late_database_observation(service):
    from datetime import date, timedelta
    from pathlib import Path

    from agentcore.domains.football.contracts import Fixture, SourceObservation
    from agentcore.domains.football.daily.service import DailyInput, window
    from agentcore.domains.football.providers import team
    from agentcore.domains.football.repositories import FootballRepository
    from agentcore.domains.football.services import FootballService

    repository = FootballRepository(service.sessions)
    football = FootballService(repository, Path("config/football/catalog.toml"))
    day = date(2100, 1, 1) + timedelta(days=uuid4().int % 20000)
    start, _ = window(day)

    def fixture(retrieved_at):
        return Fixture(
            competition="eng_pl",
            season=football.current,
            source_date=day,
            status="scheduled",
            kickoff=start + timedelta(hours=4),
            home=team(f"Test {uuid4()}"),
            away=team(f"Test {uuid4()}"),
            source=SourceObservation(
                provider="openfootball",
                source_id=str(uuid4()),
                url="https://example.test",
                retrieved_at=retrieved_at,
            ),
        )

    repository.ingest([fixture(start - timedelta(minutes=1))])
    request = DailyInput(day=day)
    initial = football.daily_research.run(request, start + timedelta(minutes=20))
    repository.ingest([fixture(start + timedelta(minutes=1))])
    repeated = FootballService(repository, Path("config/football/catalog.toml"))
    assert repeated.daily_research.run(request, start + timedelta(hours=5)) == initial
    assert initial.coverage["eng_pl"] == 1


@pytest.mark.anyio
async def test_daily_all_competitions_and_independent_audit(service):
    from datetime import date, timedelta
    from pathlib import Path

    from agentcore.contracts import AgentContext
    from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation
    from agentcore.domains.football.daily.math import CATEGORIES
    from agentcore.domains.football.daily.service import (
        DailyInput,
        DailyRun,
        audited_matches,
        window,
    )
    from agentcore.domains.football.providers import team
    from agentcore.domains.football.repositories import FootballRepository
    from agentcore.domains.football.research.challenger import ResearchModels
    from agentcore.domains.football.research.events import Registry
    from agentcore.domains.football.research.factor_engine import ADAPTIVE_FEATURE_VERSION
    from agentcore.domains.football.research.factor_models import ADAPTIVE_MODEL_VERSION, Fitted
    from agentcore.domains.football.services import FootballService

    repository = FootballRepository(service.sessions)
    football = FootballService(repository, Path("config/football/catalog.toml"))
    day = date(2200, 1, 1) + timedelta(days=uuid4().int % 20000)
    start, _ = window(day)
    rows = []
    for competition in football.enabled:
        clubs = [team(f"Synthetic {uuid4()}") for _ in range(6)]
        for index, (home, away) in enumerate(((0, 2), (0, 3), (4, 1), (5, 1), (0, 1))):
            finished = index < 4
            at = (
                start + timedelta(days=index - 5)
                if finished
                else start + timedelta(hours=2 if competition == "eng_pl" else 4)
            )
            rows.append(
                Fixture(
                    competition=competition,
                    season=football.current,
                    home=clubs[home],
                    away=clubs[away],
                    source_date=at.date(),
                    kickoff=at,
                    stage="League, 1" if competition.startswith("uefa_") else None,
                    status="finished" if finished else "scheduled",
                    result=MatchResult(home=2, away=1, regulation=(2, 1)) if finished else None,
                    source=SourceObservation(
                        provider="openfootball",
                        source_id=str(uuid4()),
                        url="https://example.test",
                        retrieved_at=start - timedelta(minutes=1),
                    ),
                )
            )
    repository.ingest(rows)
    bundles = {
        name: Fitted(
            category=name,
            names=("home.venue_goals", "home.elo"),
            centers=(1.0, 0.0),
            scales=(1.0, 1.0),
            weights=(0.25, 0.15),
            missing=(0.0, 0.0),
            intercept=0.0,
            league_offsets={},
            penalty=0.3,
            complete_features=True,
        )
        for name in ("home_goals", "away_goals")
    }
    trained = ResearchModels(
        dataset=uuid4().hex,
        trained_at=start - timedelta(hours=1),
        models=bundles,
        references={},
        version=ADAPTIVE_MODEL_VERSION,
        registry=Registry.load(),
        data_cutoff=start - timedelta(hours=2),
        feature_schema=ADAPTIVE_FEATURE_VERSION,
    )
    with repository.sessions.begin() as db:
        ResearchStore.put(
            db,
            f"factor-challenger:{trained.dataset}",
            "factor_challenger",
            {
                "models": trained.model_dump(mode="json"),
                "metrics": {
                    "model_version": ADAPTIVE_MODEL_VERSION,
                    "feature_version": ADAPTIVE_FEATURE_VERSION,
                },
            },
            trained.trained_at,
        )
    request = DailyInput(day=day)
    generated = football.daily_research.run(request, start + timedelta(minutes=5))
    assert generated.coverage == dict.fromkeys(football.enabled, 1)
    with repository.sessions() as db:
        run = DailyRun.model_validate(db.get(ResearchRow, f"daily-v2:{day}").data)
        assert not any(snapshot.day == day for snapshot, _ in audited_matches(db, run.end))
    assert len(run.rows) == 10
    assert run.evidence_version == 11
    assert all(row.conclusion and len(row.conclusion.assessments) >= 15 for row in run.rows)
    assert all(
        row.factor_review is not None
        and len(row.factor_review.factors) == len(FACTORS)
        and row.factor_review.categories["result"].production_factor_inputs
        == ("venue_attack_defence", "competition_strength")
        for row in run.rows
    )
    assert all(
        set(row.probabilities) == set(CATEGORIES) and row.snapshot.references for row in run.rows
    )
    assert all(
        row.comparison
        and row.comparison.reference.training_cutoff == start
        and row.comparison.reference.probabilities["result"] == row.probabilities["result"]
        and row.comparison.challenger is not None
        and row.comparison.challenger.identity.artifact == trained.dataset
        and row.comparison.challenger.probabilities["result"] != row.probabilities["result"]
        for row in run.rows
    )
    checked = await football.daily_research.verify(
        AgentContext(
            run_id=uuid4(),
            correlation_id=uuid4(),
            workflow_id="football_daily_research",
            permissions=frozenset({"football:daily-audit"}),
        ),
        request,
    )
    assert checked.status == "verified"
    assert checked.coverage == generated.coverage
    assert sum(len(page.splitlines()) for page in checked.owner_messages) == 10
    assert all("Deneysel" in line for page in checked.owner_messages for line in page.splitlines())
    with repository.sessions() as db:
        passed = {
            match.fixture for snapshot, match in audited_matches(db, run.end) if snapshot.day == day
        }
    assert passed == {match.fixture for match in run.rows}

    later = start + timedelta(hours=3)
    new_fixture = rows[0].model_copy(
        update={
            "kickoff": start + timedelta(hours=5),
            "source_date": start.date(),
            "status": "scheduled",
            "result": None,
            "home": team(f"New fixture {uuid4()}"),
            "source": rows[0].source.model_copy(update={"retrieved_at": later}),
        }
    )
    repository.ingest([new_fixture])
    preview = uuid4()
    reevaluation = DailyInput(reevaluate_day=day)
    latest = football.daily_research.run(
        reevaluation, later, preview_key=f"daily-preview:{preview}"
    )
    checked = await football.daily_research.verify(
        AgentContext(
            run_id=preview,
            correlation_id=uuid4(),
            workflow_id="football_prospective_test",
            permissions=frozenset({"football:daily-audit"}),
        ),
        reevaluation,
    )
    assert checked.status == "verified"
    assert latest.coverage == dict.fromkeys(football.enabled, 1) | {"eng_pl": 0}
    with repository.sessions() as db:
        original = db.get(ResearchRow, f"daily-v2:{day}")
        revised = DailyRun.model_validate(db.get(ResearchRow, f"daily-preview:{preview}").data)
        assert original.data == run.model_dump(mode="json")
        assert revised.revision_of == original.key
        assert revised.start == later and revised.end == run.end
        assert {item.fixture for item in revised.rows} == {
            item.fixture for item in run.rows if item.competition != "eng_pl"
        }


@pytest.mark.anyio
async def test_preparation_stages_are_durable_and_gate_daily_output(service, monkeypatch):
    from datetime import date, timedelta
    from pathlib import Path

    from agentcore.contracts import AgentContext
    from agentcore.domains.football.contracts import IngestionReport
    from agentcore.domains.football.daily import service as daily_module
    from agentcore.domains.football.daily.service import DailyInput, window
    from agentcore.domains.football.repositories import FootballRepository
    from agentcore.domains.football.services import FootballService

    football = FootballService(
        FootballRepository(service.sessions), Path("config/football/catalog.toml")
    )
    day = date(2300, 1, 1) + timedelta(days=uuid4().int % 20000)
    cutoff, _ = window(day)
    stages = []

    class Clock(datetime):
        @classmethod
        def now(cls, tz=UTC):
            return (cutoff - timedelta(minutes=10)).astimezone(tz)

    async def fixture(context, data):
        stages.append("fixture")
        return IngestionReport(
            title="test",
            status="verified",
            competition="multi",
            season=football.current,
            coverage=dict.fromkeys(football.enabled, 1),
        )

    async def pitch(service, **kw):
        stages.append("details")
        return {"status": "ready", "requests": 3}

    async def quality(context, data):
        stages.append("quality")
        return IngestionReport(
            title="test", status="verified", competition="multi", season=football.current
        )

    monkeypatch.setattr(daily_module, "datetime", Clock)
    monkeypatch.setattr(daily_module, "pitch_bulk", pitch)
    monkeypatch.setattr(daily_module, "pitch_coverage", lambda service: {"detail_records": 1})
    monkeypatch.setattr(football, "sync", fixture)
    monkeypatch.setattr(football, "quality", quality)
    context = AgentContext(
        run_id=uuid4(), correlation_id=uuid4(), permissions=frozenset({"football:prepare"})
    )
    first = await football.daily_research.prepare(context, DailyInput(day=day))
    second = await football.daily_research.prepare(context, DailyInput(day=day))
    assert first == second
    assert stages == ["fixture", "details", "quality"]
    assert football.daily_research.preparation(day, cutoff)["status"] == "verified"
    assert football.daily_research.preparation(day, cutoff - timedelta(minutes=15)) is None
    tomorrow = day + timedelta(days=1)
    blocked = football.daily_research.run(
        DailyInput(day=tomorrow),
        window(tomorrow)[0] + timedelta(minutes=1),
        require_preparation=True,
    )
    assert any("hazırlık eksik" in item for item in blocked.lines)
