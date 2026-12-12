from datetime import datetime
from enum import StrEnum

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from agentcore.contracts import Payload
from agentcore.platform.models import PlatformEventRow


class EventKind(StrEnum):
    TRIGGERED = "scheduled_triggered"
    MISSED = "schedule_missed"
    COMPLETED = "workflow_completed"
    REPORT = "report_completed"
    FAILED = "workflow_failed"
    CANCELLED = "workflow_cancelled"
    OVERDUE = "schedule_overdue"
    MISSING_OUTPUT = "scheduled_output_missing"
    HEALTH = "health_observed"
    DEGRADED = "service_degraded"
    RECOVERED = "service_recovered"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    PROVIDER_RECOVERED = "provider_recovered"
    QUOTA = "quota_exhausted"
    CATALOG = "catalog_observed"
    NEW_MODEL = "new_model_discovered"
    ELIGIBILITY = "model_free_eligibility_changed"
    PRICE = "model_price_changed"
    SOURCE_TRIAL_EXPIRING = "source_trial_expiring"
    EVALUATED = "evaluation_completed"
    REGRESSION = "model_regression_detected"
    MODEL_HTTP = "model_http_observed"
    INFERENCE_ATTEMPT = "inference_attempt"
    INFERENCE_CACHE = "inference_cache"
    INFERENCE_DECISION = "inference_decision"
    FOOTBALL_MODEL = "football_model_lifecycle"
    PREMIUM = "premium_financial_event"


def record(
    db: Session,
    key: str,
    kind: EventKind,
    source: str,
    now: datetime,
    data: Payload,
    *,
    notify: bool = False,
) -> None:
    db.execute(
        insert(PlatformEventRow)
        .values(key=key, kind=kind, source=source, created_at=now, data=data, notify=notify)
        .on_conflict_do_nothing(index_elements=[PlatformEventRow.key])
    )
