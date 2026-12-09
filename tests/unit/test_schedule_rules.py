from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agentcore.platform.schedule import Schedule, load
from agentcore.platform.scheduler import Scheduler

NOW = datetime(2026, 12, 7, 5, tzinfo=UTC)


def test_cron_uses_istanbul_wall_time_and_utc_storage():
    plan = Schedule(id="mock", workflow="document", cron="0 8 * * *")
    assert plan.following(NOW - timedelta(minutes=1)) == NOW
    assert plan.following(NOW) == NOW + timedelta(days=1)


def test_football_schedule_catalog_keeps_statpal_below_morning_research():
    plans = load(Path("config/football/schedules.toml"))
    statpal = plans["football_statpal_acquisition"]
    assert statpal.priority < plans["football_daily_research"].priority
    assert statpal.following(NOW) == NOW + timedelta(minutes=2)


def test_missed_policies_and_one_time():
    interval = Schedule(id="sample", workflow="document", interval_seconds=60, grace_seconds=5)
    later = NOW + timedelta(seconds=140)
    assert Scheduler._due(interval, NOW, later) == (
        NOW + timedelta(minutes=2),
        NOW + timedelta(minutes=3),
    )
    skip = interval.model_copy(update={"missed": "skip"})
    assert Scheduler._due(skip, NOW, later) == (None, NOW + timedelta(minutes=3))
    catch_up = interval.model_copy(update={"missed": "catch_up"})
    assert Scheduler._due(catch_up, NOW, later) == (NOW, NOW + timedelta(minutes=1))
    once = Schedule(id="once", workflow="document", once=NOW)
    assert Scheduler._due(once, NOW, later) == (NOW, None)
    with pytest.raises(ValueError):
        Schedule(id="bad", workflow="document", cron="* * * * *", interval_seconds=5)


def test_catch_up_has_a_bounded_backlog():
    plan = Schedule(
        id="bounded",
        workflow="document",
        interval_seconds=60,
        missed="catch_up",
        catch_up_limit=3,
    )
    now = NOW + timedelta(minutes=100)
    due, _ = Scheduler._due(plan, NOW, now)
    assert due == now - timedelta(minutes=2)
    cron = Schedule(
        id="cron", workflow="document", cron="* * * * *", missed="catch_up", catch_up_limit=3
    )
    due, _ = Scheduler._due(cron, NOW, now)
    assert due == now - timedelta(minutes=2)
