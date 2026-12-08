from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from agentcore.dashboard.api import loopback
from agentcore.dashboard.contracts import ActionRequest, PageQuery, Period
from agentcore.dashboard.privacy import safe_json
from agentcore.dashboard.read import utc_range
from agentcore.domains.football.dashboard.coverage import queue_counts
from agentcore.domains.football.pitch_bulk import CORE, EXTRA


def test_dashboard_location_and_pagination_constraints():
    assert loopback("127.0.0.1") and loopback("::1")
    assert not loopback("192.0.2.40") and not loopback("localhost.example.test")
    with pytest.raises(ValidationError):
        PageQuery(size=101)
    start, end = utc_range(Period(start=date(2026, 12, 8), end=date(2026, 12, 8)))
    assert start == datetime(2026, 12, 7, 21, tzinfo=UTC)
    assert end == datetime(2026, 12, 8, 21, tzinfo=UTC)
    with pytest.raises(ValidationError):
        ActionRequest.model_validate({"operation": "cancel", "target": "xyz", "confirm": False})


def test_dashboard_redacts_nested_credentials_and_private_reasoning():
    value = safe_json(
        {
            "fixture": "team-1",
            "output": {"home_goals": 2, "authorization": "private", "reasoning": "private"},
            "credential": "private",
            "operator_id": "private",
            "exception": "Bearer example-private",
            "provenance": "https://example.test/secret/path?api_key=private",
            "metadata": {"prompt_text": "private", "latency": 21},
        }
    )
    assert value == {
        "fixture": "team-1",
        "output": {"home_goals": 2},
        "exception": "[redacted]",
        "provenance": "https://example.test",
        "metadata": {"latency": 21},
    }


def test_pitch_dashboard_uses_the_actual_acquisition_checkpoint_key():
    scope = "tur_sl", "2026-27"
    timestamp = "2026-12-07T17:00:00Z"
    complete, pending = queue_counts(
        [(*scope, "m_test", timestamp, "finished")],
        {
            ("m_test", "stats", timestamp),
            ("m_test", "events", "different-checkpoint"),
        },
    )
    assert complete[scope] == 1
    assert pending[scope] == len(CORE) + len(EXTRA) - 1
