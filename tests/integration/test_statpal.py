import asyncio
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier, Lock
from unittest.mock import patch
from uuid import uuid4

import pytest
from pydantic import SecretStr
from sqlalchemy import delete, event, select

from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
from agentcore.domains.football.daily.specialists import statpal_lineup_context
from agentcore.domains.football.providers import ProviderFault
from agentcore.domains.football.repositories import (
    FootballRepository,
    ObservationRow,
    UsageRow,
    identity,
)
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.domains.football.services import FootballService
from agentcore.domains.football.statpal_access import Response, StatPalClient, Trial, key_binding
from agentcore.domains.football.statpal_acquisition import Work, acquire, previous_matches, run_work
from agentcore.domains.football.statpal_catalog import Catalog, League
from agentcore.domains.football.statpal_lifecycle import notice, status
from agentcore.domains.football.statpal_store import StatPalObservationRow, expire, preserve
from agentcore.domains.football.statpal_temporal import STATPAL_REPORT, licensed_experiment
from agentcore.platform.models import PlatformEventRow

pytestmark = pytest.mark.postgres
KEY = SecretStr("synthetic-statpal-example-only")


@pytest.fixture
def isolated_statpal(service):
    yield
    with service.sessions.begin() as db:
        db.execute(delete(UsageRow).where(UsageRow.provider == "statpal"))
        db.execute(delete(ResearchRow).where(ResearchRow.kind.startswith("statpal_")))
        db.execute(delete(StatPalObservationRow))
        db.execute(delete(PlatformEventRow).where(PlatformEventRow.source == "statpal"))


def verified(now, **changes):
    data = {
        "expires_at": now + timedelta(days=3),
        "verified_at": now - timedelta(hours=1),
        "evidence_reference": "Synthetic written rights fixture",
        "key_binding": key_binding(KEY),
        "request_limit": 100,
        "bandwidth_bytes": 100_000_000,
        "reset_timezone": "UTC",
        "no_request_charges": True,
        "automated_access": True,
        "local_storage": True,
        "raw_retention": "during_trial",
    }
    return Trial.model_validate(data | changes)


@pytest.mark.usefixtures("isolated_statpal")
def test_unified_shadow_keeps_first_forecast_and_records_corrected_outcome(service):
    from agentcore.domains.football.daily.math import targets
    from agentcore.domains.football.research.unified_lifecycle import PROSPECT, SETTLEMENT, settle
    from agentcore.domains.football.research.unified_model import VERSION

    now = datetime.now(UTC)
    trial = verified(now, training=True, training_existing_archive=True)
    football = FootballService(
        FootballRepository(service.sessions), Path("config/football/catalog.toml")
    )
    kickoff = now - timedelta(hours=4)
    fixture = Fixture(
        competition="eng_pl",
        season="2025-26",
        home=Team(id="unified-test-home", name="Unified test home"),
        away=Team(id="unified-test-away", name="Unified test away"),
        source_date=kickoff.date(),
        kickoff=kickoff,
        status="finished",
        result=MatchResult(home=1, away=0),
        source=SourceObservation(
            provider="synthetic",
            source_id="unified-test",
            url="",
            retrieved_at=now - timedelta(hours=1),
        ),
    )
    key = identity(fixture)
    artifact = {
        "forecast": VERSION,
        "fixture": key,
        "kickoff": kickoff.isoformat(),
        "probabilities": {
            "joint": {"result": [0.4, 0.4, 0.2]},
            "joint_statpal": {"result": [0.6, 0.25, 0.15]},
        },
    }
    with service.sessions.begin() as db:
        for identifier, minutes, expiry in (
            ("expired-shadow", 60, now - timedelta(hours=1)),
            ("first-shadow", 30, trial.end_at()),
            ("later-shadow", 15, trial.end_at()),
        ):
            preserve(
                db,
                identifier,
                "test",
                PROSPECT,
                fixture.competition,
                kickoff - timedelta(minutes=minutes),
                expiry,
                artifact,
            )
    assert settle(football, {fixture.competition: [fixture]}, trial, now) == {
        "settled_or_updated": 1,
        "fixtures_with_outcome": 1,
    }
    assert settle(football, {fixture.competition: [fixture]}, trial, now)["settled_or_updated"] == 0
    corrected = fixture.model_copy(update={"result": MatchResult(home=1, away=1)})
    assert (
        settle(football, {fixture.competition: [corrected]}, trial, now)["settled_or_updated"] == 1
    )
    with service.sessions() as db:
        original = db.scalar(
            select(StatPalObservationRow).where(StatPalObservationRow.scope == SETTLEMENT)
        )
        assert original.payload["forecast"] == "first-shadow"
        assert original.payload["observed"]["result"] == targets(1, 0)["result"]
        revisions = list(
            db.scalars(
                select(StatPalObservationRow).where(
                    StatPalObservationRow.scope == "unified_outcome_revision"
                )
            )
        )
        assert len(revisions) == 2
        assert {row.payload["observed"]["result"] for row in revisions} == {0, 1}


@pytest.mark.usefixtures("isolated_statpal")
def test_statpal_reuses_authorized_trial_archive_and_incorporates_new_batches(service, monkeypatch):
    football = FootballService(
        FootballRepository(service.sessions), Path("config/football/catalog.toml")
    )
    monkeypatch.setattr("agentcore.domains.football.statpal_temporal.MIN_NEW_BATCHES", 1)
    fixtures = []

    def keep(number, scope, *, when, expires, trained, score=(1, 0), available=None):
        day = datetime(2021, 9, number, 20, tzinfo=UTC)
        fixture = Fixture(
            competition="eng_pl",
            season="2021-22",
            home=Team(id=f"statpal-trial-{number}", name=f"StatPal test home {number}"),
            away=Team(id="statpal-trial-away", name="StatPal test away"),
            source_date=day.date(),
            kickoff=day,
            status="finished",
            result=MatchResult(home=1, away=0),
            source=SourceObservation(
                provider="synthetic", source_id=str(number), url="", retrieved_at=when
            ),
        )
        football.repository.ingest([fixture])
        key = identity(fixture)
        fixtures.append(key)
        match = {
            "provider_match": str(number),
            "competition": "eng_pl",
            "season": "2021-2022",
            "provider_stage": None,
            "day": day.date().isoformat(),
            "provider_clock": None,
            "provider_status": "FT",
            "home": fixture.home.name,
            "away": fixture.away.name,
            "team_ids": [None, None],
            "regulation_score": list(score),
            "half_time": None,
            "source_updated_at": None,
            "retrieved_at": when.isoformat(),
            "available_at": (available or when).isoformat(),
            "phase": "post_match",
            "mapping": {"state": "matched", "canonical": key, "reason": "synthetic"},
            "details": {},
        }
        with service.sessions.begin() as db:
            preserve(
                db,
                key,
                key,
                scope,
                "eng_pl",
                when,
                expires,
                {
                    "matches": [match],
                    "training_allowed": trained,
                },
            )
        return key

    def reports():
        with service.sessions() as db:
            return list(
                db.scalars(
                    select(StatPalObservationRow)
                    .where(StatPalObservationRow.scope == STATPAL_REPORT)
                    .order_by(StatPalObservationRow.retrieved_at)
                )
            )

    try:
        # Ingestion records the actual arrival; the replay cutoff uses the same live clock.
        instant = datetime.now(UTC) + timedelta(seconds=2)
        with pytest.raises(ValueError, match="Existing archive training requires training rights"):
            verified(instant, training_existing_archive=True)
        trial = verified(instant, training=True, training_existing_archive=True)
        before = instant - timedelta(minutes=2)
        old = keep(1, "fixtures", when=before, expires=trial.end_at(), trained=False)
        keep(2, "stats", when=before, expires=trial.end_at() + timedelta(days=1), trained=False)
        keep(3, "stats", when=before, expires=trial.end_at(), trained=False, score=(2, 0))
        keep(
            4,
            "stats",
            when=before,
            expires=trial.end_at(),
            trained=False,
            available=instant + timedelta(days=1),
        )
        licensed_experiment(football, verified(instant, training=True), instant)
        assert reports() == []
        licensed_experiment(football, trial, instant)
        assert [row.payload["fixtures"] for row in reports()] == [1]
        assert reports()[0].retain_until == trial.end_at()

        later = instant + timedelta(minutes=1)
        keep(5, "stats", when=later, expires=trial.end_at(), trained=True)
        licensed_experiment(football, trial, later)
        assert [row.payload["fixtures"] for row in reports()] == [1, 2]
        with service.sessions() as db:
            assert db.get(StatPalObservationRow, old).payload["training_allowed"] is False
    finally:
        with service.sessions.begin() as db:
            db.execute(delete(ObservationRow).where(ObservationRow.identity.in_(fixtures)))


@pytest.mark.usefixtures("isolated_statpal")
def test_statpal_budget_is_atomic_and_does_not_persist_query_secrets(service):
    now = datetime.now(UTC)
    body = gzip.compress(
        json.dumps({"request_count": 6, "access_key": KEY.get_secret_value()}).encode()
    )
    sent = []

    def reply(path, params, _maximum):
        assert path == "/api/user-request-count"
        assert params["access_key"] == KEY.get_secret_value()
        sent.append(path)
        return Response(200, body, "gzip")

    with pytest.raises(ProviderFault, match="statpal_trial_unverified"):
        StatPalClient(service.sessions, KEY, transport=reply).fetch("usage", {})
    client = StatPalClient(
        service.sessions, KEY, trial=verified(now, request_limit=1), transport=reply
    )

    def attempt(_):
        try:
            return client.fetch("usage", {})["request_count"]
        except ProviderFault as error:
            return str(error)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert set(pool.map(attempt, range(2))) == {6, "statpal_request_limit"}
    assert len(sent) == 1
    with service.sessions() as db:
        usage = db.get(UsageRow, ("statpal", now.date()))
        assert (usage.requests, usage.received_bytes, usage.held_bytes) == (1, len(body), 0)
        receipts = db.scalars(select(ResearchRow).where(ResearchRow.kind == "statpal_http")).all()
        assert len(receipts) == 1
        assert KEY.get_secret_value() not in json.dumps(receipts[0].data)
    closed = verified(now, expires_at=now + timedelta(minutes=8))
    with pytest.raises(ProviderFault, match="trial_window_closed"):
        StatPalClient(service.sessions, KEY, trial=closed, transport=reply).fetch("usage", {})
    local_only = verified(
        now, expires_at=None, local_until=now + timedelta(days=13), no_request_charges=False
    )
    assert local_only.expires_at is None and local_only.end_at() == now + timedelta(days=13)
    with pytest.raises(ProviderFault, match="request_cost_unverified"):
        StatPalClient(service.sessions, KEY, trial=local_only, transport=reply).fetch("usage", {})
    assert len(sent) == 1

    authorized = verified(
        now,
        expires_at=None,
        local_until=now + timedelta(hours=2),
        no_request_charges=False,
        request_charges_authorized=True,
        request_limit=2,
    )
    missing_storage = authorized.model_copy(update={"local_storage": False})
    with pytest.raises(ProviderFault, match="storage_permission_pending"):
        StatPalClient(service.sessions, KEY, trial=missing_storage, transport=reply).fetch(
            "usage", {}
        )
    paid_allowed = StatPalClient(service.sessions, KEY, trial=authorized, transport=reply)
    assert paid_allowed.fetch("usage", {})["request_count"] == 6
    with pytest.raises(ProviderFault, match="statpal_request_limit"):
        paid_allowed.fetch("usage", {})
    assert len(sent) == 2


@pytest.mark.usefixtures("isolated_statpal")
def test_concurrent_statpal_downloads_share_one_ledger_connection_at_a_time(service):
    now = datetime.now(UTC)
    engine = service.sessions.kw["bind"]
    barrier = Barrier(4)
    monitor = Lock()
    checked_out = peak = 0

    def checkout(*_):
        nonlocal checked_out, peak
        with monitor:
            checked_out += 1
            peak = max(peak, checked_out)

    def checkin(*_):
        nonlocal checked_out
        with monitor:
            checked_out -= 1

    def reply(_path, _params, _maximum):
        barrier.wait(timeout=5)
        return Response(200, b'{"request_count": 4}')

    event.listen(engine, "checkout", checkout)
    event.listen(engine, "checkin", checkin)
    try:
        client = StatPalClient(service.sessions, KEY, trial=verified(now), transport=reply)
        with ThreadPoolExecutor(max_workers=4) as pool:
            assert list(
                pool.map(lambda _: client.fetch("usage", {})["request_count"], range(4))
            ) == [4, 4, 4, 4]
        assert checked_out == 0 and peak == 1
    finally:
        event.remove(engine, "checkout", checkout)
        event.remove(engine, "checkin", checkin)


@pytest.mark.usefixtures("isolated_statpal")
def test_statpal_resume_preserves_checkpoints_and_expiry_deletes_only_due_observations(service):
    now = datetime.now(UTC)
    trial = verified(now)
    localsvc = FootballService(
        FootballRepository(service.sessions), Path("config/football/catalog.toml")
    )
    native = {
        "main_id": "400001",
        "date": "08.12.2026",
        "time": "20:00",
        "status": "FT",
        "home": {"id": "10", "name": "Synthetic home", "score": "1"},
        "away": {"id": "12", "name": "Synthetic away", "score": "0"},
        "team_stats": {"home": {"shots": {"total": "12"}, "secret": KEY.get_secret_value()}},
    }
    calls = []

    def reply(path, _params, _maximum):
        calls.append(path)
        if path.endswith("user-request-count"):
            payload = {"request_count": 0, "current_date": now.date().isoformat()}
        elif path.endswith("injuries-suspensions"):
            payload = {"injuries_suspensions": {"league": [{"id": "3037", "match": []}]}}
        elif path.endswith("standings"):
            payload = {"standings": {"league": "Synthetic league"}}
        else:
            payload = {"matches": {"tournament": {"stage": {"week": {"match": [native]}}}}}
        return Response(200, json.dumps(payload).encode())

    client = StatPalClient(service.sessions, KEY, trial=trial, transport=reply)
    catalog = Catalog(
        checked_at=now,
        unresolved=(),
        leagues=(
            League(
                competition="eng_pl",
                statpal_id="3037",
                active_season="2026-2027",
                matches=(),
                standings=(),
            ),
        ),
    )
    with service.sessions.begin() as db:
        ResearchStore.put(
            db, "statpal-catalog:fixture", "statpal_catalog", catalog.model_dump(mode="json"), now
        )
        preserve(db, "x" * 64, "y" * 64, "player", None, now, now - timedelta(seconds=1), {})
    with patch("agentcore.domains.football.statpal_acquisition.client_for", return_value=client):
        first = asyncio.run(acquire(localsvc, maximum=2))
        second = asyncio.run(acquire(localsvc, maximum=2))
    assert first["expired"] == 1 and first["outcomes"] == {"observed": 1}
    assert second["outcomes"] == {"observed": 1}
    assert calls[1].endswith("matches")
    assert calls[3].endswith("injuries-suspensions")
    manual = Work("fixtures", "eng_pl", {"league": "3037"}, 1, "2026-2027", "2026-27")
    assert run_work(localsvc, client, manual, {}, {"3037"}) == "observed"
    with service.sessions.begin() as db:
        rows = db.scalars(select(StatPalObservationRow)).all()
        assert len(rows) == 2 and expire(db) == 0
        assert all(row.retain_until == trial.expires_at for row in rows)
        batch = next(row for row in rows if row.scope == "fixtures")
        sample = batch.payload["matches"][0]
        assert sample["phase"] == "post_match"
        assert sample["published_at"] is None and sample["mapping"]["state"] == "unresolved"
        assert KEY.get_secret_value() not in json.dumps(sample)
        coverage = status(db, now, trial, localsvc.statpal_seasons, tuple(localsvc.enabled))
        progress = coverage["progress"]
        assert progress["storage_bytes"] > 0
        assert progress["totals"]["fixtures"] == 1
        assert len(progress["coverage"]) == 70
        assert progress["seasons"][0] == "2020-2021"
        assert coverage["provider_requests"] == 0
        run = str(uuid4())
        notice(db, trial, run, now)
        notice(db, trial, run, now + timedelta(minutes=1))
        notice(db, trial, run, now + timedelta(hours=24))
        notice(db, trial, run, now + timedelta(hours=48))
        assert (
            len(
                db.scalars(
                    select(PlatformEventRow).where(PlatformEventRow.source == "statpal")
                ).all()
            )
            == 3
        )


@pytest.mark.usefixtures("isolated_statpal")
def test_statpal_uses_latest_checkpoint_when_a_snapshot_reappears(service):
    now = datetime.now(UTC)
    trial = verified(now)
    football = FootballService(
        FootballRepository(service.sessions), Path("config/football/catalog.toml")
    )
    dates = iter(("08.12.2026", "09.12.2026", "08.12.2026"))

    def reply(_path, _params, _maximum):
        row = {
            "main_id": "801",
            "date": next(dates),
            "home": {"name": "Synthetic home"},
            "away": {"name": "Synthetic away"},
        }
        body = {"matches": {"match": [row]}}
        return Response(200, json.dumps(body).encode())

    client = StatPalClient(service.sessions, KEY, trial=trial, transport=reply)
    for refresh in ("first", "correction", "reversal"):
        work = Work("fixtures", "eng_pl", {"league": "3037"}, 0, refresh, "2026-27")
        assert run_work(football, client, work, {}, {"3037"}) == "observed"
    with service.sessions.begin() as db:
        saved, _ = previous_matches(db, now, football.statpal_seasons)
        assert [item.day.isoformat() for item in saved] == ["2026-12-08"]
        assert len(db.scalars(select(StatPalObservationRow)).all()) == 2
        preserve(
            db,
            "f" * 64,
            "e" * 64,
            "temporal_experiment",
            None,
            now,
            now - timedelta(seconds=1),
            {"mode": "synthetic"},
        )
        assert expire(db) == 1
        assert len(db.scalars(select(StatPalObservationRow)).all()) == 2


@pytest.mark.usefixtures("isolated_statpal")
def test_statpal_lineup_context_requires_confirmed_point_in_time_evidence_and_derived_rights(
    service,
):
    now = datetime.now(UTC)
    match = "f" * 64
    team = {"starting_xi": [{"id": f"{i}"} for i in range(1, 12)], "team_formation": "4-3-3"}
    payload = {
        "canonical": match,
        "kind": "observed",
        "phase": "pre_match",
        "derived_context_allowed": True,
        "available_at": now.isoformat(),
        "content": {"home": team, "away": team},
    }
    with service.sessions.begin() as db:
        preserve(
            db,
            "a" * 64,
            "b" * 64,
            "lineups",
            "uefa_cl",
            now,
            now + timedelta(days=1),
            payload | {"derived_context_allowed": False},
        )
        preserve(
            db,
            "b" * 64,
            "b" * 64,
            "lineups",
            "uefa_cl",
            now,
            now + timedelta(days=1),
            payload | {"phase": "post_match"},
        )
        assert statpal_lineup_context(db, {match}, now) == {}
        preserve(
            db, "c" * 64, "b" * 64, "lineups", "uefa_cl", now, now + timedelta(days=1), payload
        )
        assert statpal_lineup_context(db, {match}, now - timedelta(seconds=1)) == {}
        findings = statpal_lineup_context(db, {match}, now)[match]
        assert {row.factor: row.value for row in findings} == {
            "starting_lineups": [11, 11],
            "formation": ["4-3-3", "4-3-3"],
        }
