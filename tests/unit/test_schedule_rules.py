from datetime import UTC, datetime, timedelta

import pytest

from agentcore.platform.schedule import Schedule
from agentcore.platform.scheduler import Scheduler

NOW = datetime(2026, 12, 7, 5, tzinfo=UTC)


def test_cron_uses_istanbul_wall_time_and_utc_storage():
    plan = Schedule(id="mock", workflow="document", cron="0 8 * * *")
    assert plan.following(NOW - timedelta(minutes=1)) == NOW
    assert plan.following(NOW) == NOW + timedelta(days=1)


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
