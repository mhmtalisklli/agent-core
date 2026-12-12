from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, select

from agentcore.contracts import Contract
from agentcore.dashboard.contracts import Page, PageQuery, Period
from agentcore.dashboard.privacy import safe_json
from agentcore.dashboard.read import ReadStore, like, object_of, today, utc_range
from agentcore.persistence.models import ModelCallRow
from agentcore.platform.models import PlatformEventRow
from agentcore.providers.catalog import ModelCatalog
from agentcore.providers.premium_budget import premium_mode
from agentcore.providers.quota import OPENROUTER_RPD, OPENROUTER_RPM, windows


class UsageQuery(PageQuery, Period):
    provider: str | None = None


class Call(Contract):
    id: str
    at: datetime
    provider: str
    model: str
    correlation: str
    purpose: str
    status: str
    fallback: bool
    fallback_reason: str | None
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    duration_ms: int | None
    eligibility: str | None
    inference: int | None


def measures() -> tuple[Any, ...]:
    call = ModelCallRow
    return (
        func.count().label("calls"),
        func.count()
        .filter(call.outcome.in_(("validated", "success", "succeeded")))
        .label("successful"),
        func.count()
        .filter(call.outcome.not_in(("validated", "success", "succeeded", "reserved")))
        .label("failed"),
        func.count().filter(call.outcome == "reserved").label("reserved"),
        func.sum(call.input_tokens).label("input_tokens"),
        func.sum(call.output_tokens).label("output_tokens"),
        func.sum(call.api_cost_usd).label("cost_usd"),
        func.count().filter(call.api_cost_usd.is_(None)).label("unknown_cost"),
        func.count().filter(call.fallback.is_(True)).label("fallbacks"),
        func.avg(call.duration_ms).label("latency_ms"),
    )


class Usage:
    def __init__(self, store: ReadStore) -> None:
        self.store = store

    def ledger(self, opts: UsageQuery) -> Page[Call]:
        m = ModelCallRow
        query = select(m)
        start, end = utc_range(opts)
        if start:
            query = query.where(m.created_at >= start)
        if end:
            query = query.where(m.created_at < end)
        if opts.provider:
            query = query.where(m.provider == opts.provider)
        if opts.q.strip():
            term = like(opts.q)
            query = query.where(
                m.model.ilike(term) | m.prompt_version.ilike(term) | m.outcome.ilike(term)
            )
        column = {
            "provider": m.provider,
            "model": m.model,
            "duration_ms": m.duration_ms,
            "status": m.outcome,
        }.get(opts.sort, m.created_at)
        with self.store.snapshot() as db:
            total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
            rows = list(
                db.scalars(
                    query.order_by(column.asc() if opts.direction == "asc" else column.desc(), m.id)
                    .offset(opts.offset)
                    .limit(opts.size)
                )
            )
            platform = {
                item.key: item.data
                for item in db.scalars(
                    select(PlatformEventRow).where(
                        PlatformEventRow.key.in_([f"model-http:{row.id}" for row in rows]),
                    )
                )
            }
            # A fallback is the next attempt in the same correlated model operation.
            reasons = {}
            for row in rows:
                if row.fallback:
                    reasons[row.id] = db.scalar(
                        select(m.outcome)
                        .where(
                            m.correlation_id == row.correlation_id,
                            m.prompt_version == row.prompt_version,
                            m.created_at < row.created_at,
                        )
                        .order_by(m.created_at.desc())
                        .limit(1)
                    )
            result = []
            for row in rows:
                detail = platform.get(f"model-http:{row.id}", {})
                inference = detail.get("inference")
                result.append(
                    Call(
                        id=str(row.id),
                        at=row.created_at,
                        provider=row.provider,
                        model=row.model,
                        correlation=str(row.correlation_id),
                        purpose=row.prompt_version,
                        status=row.outcome,
                        fallback=row.fallback,
                        fallback_reason=reasons.get(row.id),
                        input_tokens=row.input_tokens,
                        output_tokens=row.output_tokens,
                        cost_usd=row.api_cost_usd,
                        duration_ms=row.duration_ms,
                        eligibility=str(detail["eligibility"])
                        if detail.get("eligibility")
                        else None,
                        inference=inference if type(inference) is int else None,
                    )
                )
            return Page(items=result, total=total, page=opts.page, size=opts.size)

    def snapshot(self, catalogs: list[ModelCatalog], period: Period) -> dict[str, Any]:
        start, end = utc_range(period)
        now = datetime.now(UTC)
        m = ModelCallRow
        predicates = []
        if start:
            predicates.append(m.created_at >= start)
        if end:
            predicates.append(m.created_at < end)
        day = func.date_trunc("day", func.timezone("Europe/Istanbul", m.created_at)).label("day")
        configured: dict[str, dict[str, Any]] = {}
        for catalog in catalogs:
            for model in catalog.models:
                configured.setdefault(model.provider, {})[model.model] = {
                    "model": model.model,
                    "enabled": model.enabled,
                    "revision": model.revision,
                    "input_cost_usd": model.input_cost_usd,
                    "output_cost_usd": model.output_cost_usd,
                }
        with self.store.snapshot() as db:
            rows = [
                dict(row)
                for row in db.execute(
                    select(m.provider, *measures()).where(*predicates).group_by(m.provider)
                ).mappings()
            ]
            timeline = [
                dict(row)
                for row in db.execute(
                    select(day, m.provider, *measures())
                    .where(*predicates, m.created_at >= now - timedelta(days=366))
                    .group_by(day, m.provider)
                    .order_by(day)
                ).mappings()
            ]
            quota = []
            # The newest receipt per provider and model carries producer-observed windows.
            model_name = PlatformEventRow.data["model"].astext
            latest = (
                select(PlatformEventRow)
                .where(
                    PlatformEventRow.kind == "model_http_observed",
                    PlatformEventRow.created_at >= now - timedelta(days=2),
                )
                .distinct(PlatformEventRow.source, model_name)
                .order_by(
                    PlatformEventRow.source,
                    model_name,
                    PlatformEventRow.created_at.desc(),
                )
                .limit(100)
            )
            for row in db.scalars(latest):
                observed = object_of(row.data.get("quota"))
                quota.append(
                    {
                        "provider": row.source,
                        "model": row.data.get("model"),
                        "at": row.created_at,
                        "eligibility": row.data.get("eligibility"),
                        "retry_at": observed.get("retry_at"),
                        "limits": [item.model_dump(mode="json") for item in windows(observed)],
                        "zero_cost_confirmed": observed.get("provider_confirmed_zero_cost"),
                        "state": "stale"
                        if now - row.created_at > timedelta(hours=1)
                        else "observed",
                    }
                )
            return {
                "period": period.model_dump(mode="json"),
                "policy": premium_mode(db),
                "ordinary_route": "FREE_ONLY",
                "providers": rows,
                "models": configured,
                "history": timeline,
                "quotas": quota,
                "openrouter_policy": {
                    "requests_per_minute": OPENROUTER_RPM,
                    "requests_per_day": OPENROUTER_RPD,
                },
            }

    def daily(self, catalogs: list[ModelCatalog]) -> dict[str, Any]:
        day = today()
        return self.snapshot(catalogs, Period(start=day, end=day))

    def call(self, key: str) -> dict[str, Any] | None:
        with self.store.snapshot() as db:
            receipt = db.get(PlatformEventRow, f"model-http:{key}")
            if not receipt:
                return None
            value = receipt.data
            return {
                "at": receipt.created_at,
                "provider": receipt.source,
                "model": value.get("model"),
                "eligibility": value.get("eligibility"),
                "inference": value.get("inference"),
                "quota": safe_json(value.get("quota")),
                "response": safe_json(value.get("metadata")),
            }
