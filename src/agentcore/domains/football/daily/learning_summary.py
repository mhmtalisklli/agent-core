"""Project actual learning receipts, statistical measurements and spend for the owner."""

from collections import Counter
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agentcore.domains.football.daily.error_research import EXPERIMENT, FINDING, TASK
from agentcore.domains.football.daily.evaluation import KIND, RECOVERY_KIND
from agentcore.domains.football.research.result_calibration import (
    CANDIDATE,
    DIAGNOSTIC,
    SETTLEMENT,
    SHADOW,
)
from agentcore.domains.football.research.store import ResearchRow
from agentcore.domains.football.statpal_store import StatPalObservationRow, retained
from agentcore.platform.models import PlatformEventRow
from agentcore.providers.premium_budget import (
    RECONSTRUCTION_EXPERIMENT,
    cost_totals,
    financial_rows,
)


def learning_summary(db: Session, now: datetime) -> dict[str, Any]:
    row = ResearchRow
    since = now - timedelta(days=1)
    recent = row.created_at.between(since, now)
    counts = {
        kind: count
        for kind, count in db.execute(
            select(row.kind, func.count())
            .where(
                recent,
                row.kind.in_(
                    (
                        TASK,
                        FINDING,
                        "factor_challenger",
                        "factor_discovery",
                        "forecast_feedback",
                        CANDIDATE,
                    )
                ),
            )
            .group_by(row.kind)
        )
    }
    outcomes = {
        kind: count
        for kind, count in db.execute(
            select(row.kind, func.count(func.distinct(row.data["fixture"].astext)))
            .where(
                recent,
                row.kind.in_((KIND, RECOVERY_KIND)),
                row.data["outcome"]["state"].astext == "settled",
            )
            .group_by(row.kind)
        )
    }
    experiments = Counter(
        db.scalars(select(row.data["status"].astext).where(recent, row.kind == EXPERIMENT))
    )
    significant = (
        db.scalar(
            select(func.count())
            .select_from(row)
            .where(
                recent,
                row.kind == TASK,
                func.jsonb_array_length(row.data["significant_events"]) > 0,
            )
        )
        or 0
    )
    outstanding = (
        db.scalar(
            select(func.count())
            .select_from(row)
            .where(
                row.kind == TASK,
                ~row.key.in_(
                    select(row.data["task"].astext).where(
                        row.kind == FINDING, row.data["task"].astext.is_not(None)
                    )
                ),
            )
        )
        or 0
    )
    shadow = {
        kind: count
        for kind, count in db.execute(
            select(row.kind, func.count(func.distinct(row.data["fixture"].astext)))
            .where(row.kind.in_((SHADOW, SETTLEMENT)), row.created_at <= now)
            .group_by(row.kind)
        )
    }
    latest = db.scalar(
        select(row)
        .where(row.kind == DIAGNOSTIC, row.created_at <= now)
        .order_by(row.created_at.desc())
        .limit(1)
    )
    trial = StatPalObservationRow
    variants = db.scalar(
        select(trial.payload["report"])
        .where(
            trial.scope == "unified_model",
            retained(now),
            trial.payload["report"]["conversion_protocol"].astext.is_not(None),
        )
        .order_by(trial.retrieved_at.desc())
        .limit(1)
    )
    fitted = (
        db.scalar(
            select(func.count())
            .select_from(trial)
            .where(
                trial.scope == "unified_model",
                trial.retrieved_at.between(since, now),
                retained(now),
            )
        )
        or 0
    )
    paid = financial_rows(db, "reservation", RECONSTRUCTION_EXPERIMENT)
    spent, held = cost_totals(paid)
    grant = db.get(PlatformEventRow, "premium:task-022-grant")
    maximum = Decimal(str(grant.data["maximum_usd"])) if grant else Decimal(0)
    current_paid = sum(
        (
            Decimal(str(r.data["actual_usd"]))
            for r in paid
            if r.created_at >= since and r.data.get("actual_usd") is not None
        ),
        Decimal(0),
    )
    report: dict[str, Any] = {
        "evaluated": outcomes.get(KIND, 0),
        "recovered": outcomes.get(RECOVERY_KIND, 0),
        "significant": significant,
        "hypotheses": counts.get(TASK, 0),
        "findings": counts.get(FINDING, 0),
        "historical_measured": experiments["measured"],
        "historical_insufficient": experiments["insufficient_competition_history"],
        "pending": outstanding,
        "adaptive_training": counts.get("factor_challenger", 0),
        "unified_training": fitted,
        "calibration_training": counts.get(CANDIDATE, 0),
        "feedback_updates": counts.get("forecast_feedback", 0),
        "shadow_issued": shadow.get(SHADOW, 0),
        "shadow_settled": shadow.get(SETTLEMENT, 0),
        "calibration_diagnostic": latest.data if latest else None,
        "conversion_measurements": [
            entry
            for entry in (variants or {}).get("metrics", [])
            if entry.get("target") == "shots_on_target"
            and entry.get("competition") == "all"
            and entry.get("arm") in ("joint", "conversion_beta_binomial", "conversion_thinning")
        ],
        "paid_today_usd": str(current_paid),
        "paid_task_usd": str(spent),
        "pending_paid_usd": str(held),
        "remaining_authorized_usd": str(max(Decimal(0), maximum - spent - held)),
    }
    return report


def learning_lines(summary: dict[str, Any]) -> list[str]:
    training = sum(
        summary[key] for key in ("adaptive_training", "unified_training", "calibration_training")
    )
    lines = [
        "Son 24 saatte öğrenme",
        (
            f"{summary['evaluated']} maç değerlendirildi, "
            f"{summary['recovered']} maç arşivden kurtarıldı. "
            f"{summary['significant']} belirgin hata, "
            f"{summary['historical_measured']} ölçülen deney."
        ),
        (
            f"Eğitim {training} · Sayısal geri bildirim {summary['feedback_updates']} · "
            f"Bekleyen inceleme {summary['pending']}."
        ),
    ]
    diagnostic = summary.get("calibration_diagnostic") or {}
    metrics = diagnostic.get("scores", {})
    before = metrics.get("adaptive", {}).get("result", {}).get("log_loss")
    after = metrics.get("calibrated", {}).get("result", {}).get("log_loss")
    if isinstance(before, (float, int)) and isinstance(after, (float, int)):
        lines.append(
            f"Maç sonucu kalibrasyonu · Tarihsel {diagnostic['test']} maçta log loss "
            f"{before:.3f} → {after:.3f}. "
            f"Gölge {summary['shadow_settled']}/{summary['shadow_issued']}."
        )
    if not training and not summary["historical_measured"] and not summary["feedback_updates"]:
        lines.append(
            "Bu dönemde yeni model eğitimi veya doğrulanmış öğrenme kazanımı kayda geçmedi."
        )
    lines.append(
        f"TASK-022 öğretmen harcaması {summary['paid_task_usd']} USD · "
        f"Kalan plan limiti {summary['remaining_authorized_usd']} USD."
    )
    return lines
