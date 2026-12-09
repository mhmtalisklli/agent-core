"""Aggregate inference telemetry without exposing payloads, keys or reasoning traces."""

from collections import Counter
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from agentcore.dashboard.contracts import Period
from agentcore.dashboard.read import ReadStore, utc_range
from agentcore.platform.events import EventKind
from agentcore.platform.models import PlatformEventRow
from agentcore.providers.premium_budget import public_status


def summary(store: ReadStore, period: Period) -> dict[str, Any]:
    now = datetime.now(UTC)
    start, end = utc_range(period)
    row = PlatformEventRow
    query = select(row).where(
        row.kind.in_((EventKind.INFERENCE_ATTEMPT, EventKind.INFERENCE_DECISION))
    )
    if start:
        query = query.where(row.created_at >= start)
    if end:
        query = query.where(row.created_at < end)
    with store.snapshot() as db:
        events = list(db.scalars(query.order_by(row.created_at.desc(), row.key.desc())))
        premium = public_status(db, now)
    states = Counter(
        str(item.data["decision"]) for item in events if item.kind == EventKind.INFERENCE_DECISION
    )
    groups: dict[tuple[str, str, str], dict[str, Any]] = {}
    circuits: dict[str, dict[str, Any]] = {}
    supported: Counter[str] = Counter()
    inputs = outputs = unknown = successful = physical = fallbacks = 0
    estimated_input_avoided = 0
    benchmark = None
    for item in events:
        data = item.data
        if item.kind == EventKind.INFERENCE_DECISION:
            if data["decision"] == "controlled_benchmark" and benchmark is None:
                benchmark = data.get("comparison")
            if data["decision"] == "cache_hit":
                estimated_input_avoided += int(str(data.get("saved_input_tokens") or 0))
            if data["decision"] == "research_experiment_linked":
                supported[item.source] += int(str(data.get("resolved") or 0))
        if scope := data.get("circuit"):
            circuits.setdefault(
                str(scope),
                {
                    "model": data.get("model"),
                    "provider": item.source,
                    "purpose": data.get("purpose"),
                    "last_outcome": data.get("outcome") or data.get("decision"),
                    "recovery_at": data.get("recovery_at"),
                },
            )
        if item.kind != EventKind.INFERENCE_ATTEMPT:
            continue
        observed = (
            int(str(data.get("inference") or 0)) if item.source not in {"ollama", "mock"} else 1
        )
        physical += observed
        known = data.get("cost_usd")
        input_tokens = int(str(data.get("input_tokens") or 0))
        output_tokens = int(str(data.get("output_tokens") or 0))
        ok = data.get("outcome") == "validated"
        inputs += input_tokens
        outputs += output_tokens
        unknown += int(known is None and observed > 0)
        successful += int(ok)
        fallbacks += int(bool(data.get("fallback")) and observed > 0)
        for kind, name in (
            ("model", data.get("model")),
            ("agent", data.get("agent")),
            ("task", data.get("task") or data.get("purpose")),
        ):
            key = kind, item.source, str(name)
            group = groups.setdefault(
                key,
                {
                    "group": kind,
                    "provider": item.source,
                    "name": name,
                    "purpose": data.get("purpose"),
                    "requests": 0,
                    "validated": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": 0.0,
                    "unknown_cost": 0,
                },
            )
            group["requests"] += observed
            group["validated"] += int(ok)
            group["input_tokens"] += input_tokens
            group["output_tokens"] += output_tokens
            group["cost_usd"] += float(known) if isinstance(known, (float, int)) else 0
            group["unknown_cost"] += int(known is None and observed > 0)
    return {
        "premium": premium,
        "benchmark": benchmark,
        "decisions": dict(states),
        "physical_requests": physical,
        "input_tokens": inputs,
        "output_tokens": outputs,
        "validated": successful,
        "unknown_cost": unknown,
        "fallbacks": fallbacks,
        "estimated_cached_input_tokens": estimated_input_avoided,
        "average_tokens": (inputs + outputs) / physical if physical else None,
        "groups": sorted(groups.values(), key=lambda item: -item["requests"])[:120],
        "circuits": list(circuits.values())[:40],
        "successful_experiments": dict(supported),
    }
