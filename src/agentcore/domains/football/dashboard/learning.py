"""Read investigation, experiment and rolling model evidence for the local dashboard."""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select

from agentcore.dashboard.read import ReadStore
from agentcore.domains.football.daily.error_research import ANALYSIS, FINDING, TASK
from agentcore.domains.football.daily.evaluation import Settlement, current_evaluations
from agentcore.domains.football.daily.learning_summary import learning_summary
from agentcore.domains.football.research.adaptive_study import PROTOCOL_REVISION, preferred_artifact
from agentcore.domains.football.research.context_lifecycle import inventory
from agentcore.domains.football.research.error_study import STUDY_REVISION
from agentcore.domains.football.research.store import ResearchRow


def snapshot(store: ReadStore) -> dict[str, Any]:
    row = ResearchRow
    now = datetime.now(UTC)
    with store.snapshot() as db:
        counts = {
            kind: count
            for kind, count in db.execute(
                select(row.kind, func.count())
                .where(row.kind.in_((ANALYSIS, TASK)))
                .group_by(row.kind)
            )
        }
        latest_studies = select(row).where(
            row.kind == FINDING,
            row.data["study_revision"].astext == STUDY_REVISION,
        )
        completed = db.scalar(select(func.count()).select_from(latest_studies.subquery())) or 0
        findings = list(db.scalars(latest_studies.order_by(row.created_at.desc(), row.key)))
        reviewed = {str(item.data["task"]): item.data for item in findings}
        tasks = list(
            db.scalars(
                select(row)
                .where(row.kind == TASK)
                .order_by(
                    row.key.in_(reviewed).asc(),
                    row.data["delivered_report"].astext.is_(None),
                    row.data["kickoff"].astext.desc(),
                    row.data["category"].astext,
                    row.key,
                )
                .limit(120)
            )
        )
        evidence = {
            str(reviewed[item.key]["experiment"]) for item in tasks if item.key in reviewed
        } | {str(item.data["analysis"]) for item in tasks}
        details = {
            item.key: item.data for item in db.scalars(select(row).where(row.key.in_(evidence)))
        }
        display = []
        for item in tasks:
            task = item.data
            finding = reviewed.get(item.key, {})
            experiment = details.get(str(finding.get("experiment")), {})
            analysis = details.get(str(task.get("analysis")), {})
            display.append(
                {
                    "id": item.key,
                    "fixture": task.get("fixture"),
                    "forecast": task.get("forecast"),
                    "teams": analysis.get("teams"),
                    "competition": task.get("competition"),
                    "kickoff": task.get("kickoff"),
                    "category": task.get("category"),
                    "expected": task.get("expected"),
                    "actual": task.get("actual"),
                    "signed_error": task.get("signed_error"),
                    "hypotheses": task.get("hypotheses"),
                    "reviewed": bool(finding),
                    "historical_recovery": bool(task.get("recovery_manifest")),
                    "significant": bool(task.get("significant_events")),
                    "experiment": experiment.get("status"),
                    "history": experiment.get("available_by_season"),
                    "outcomes": experiment.get("results"),
                }
            )
        pinned = preferred_artifact(db, now)
        models = list(
            db.scalars(
                select(row)
                .where(
                    row.kind == "factor_challenger",
                    row.data["metrics"]["protocol_revision"].astext == str(PROTOCOL_REVISION),
                )
                .order_by(row.created_at.desc())
                .limit(15)
            )
        )
        if pinned and pinned.key not in {item.key for item in models}:
            models.append(pinned)
        shadows: dict[str, dict[str, set[str]]] = {}
        for record in current_evaluations(db, as_of=now):
            settlement = Settlement.model_validate(record.data)
            for value in settlement.evaluations:
                if value.lane in {"adaptive_shadow", "shadow_count"}:
                    by_state = shadows.setdefault(value.artifact, {})
                    by_state.setdefault(value.state, set()).add(settlement.fixture)
        history = []
        for item in models:
            metrics = item.data.get("metrics")
            if not isinstance(metrics, dict):
                continue
            provenance = metrics.get("event_provenance")
            result = metrics.get("joint_goals")
            by_state = shadows.get(str(metrics.get("dataset")), {})
            history.append(
                {
                    "id": item.key,
                    "at": item.created_at,
                    "version": metrics.get("model_version"),
                    "state": "preferred" if pinned and item.key == pinned.key else "candidate",
                    "reason": metrics.get("choice_reason")
                    if not pinned or item.key != pinned.key
                    else "last_audited_research_model",
                    "latest_training_match": metrics.get("latest_training_match"),
                    "windows": provenance.get("population") if isinstance(provenance, dict) else {},
                    "result_comparison": result.get("result") if isinstance(result, dict) else None,
                    "prospective": {key: len(value) for key, value in by_state.items()},
                    "changes": metrics.get("parameter_stability"),
                }
            )
        performance = db.scalar(
            select(row.data["category_scorecards"])
            .where(
                row.kind == "daily_performance",
                row.data["period"].astext == "day",
                row.data["category_scorecards"].is_not(None),
            )
            .order_by(row.created_at.desc())
            .limit(1)
        )
        return {
            "daily_summary": learning_summary(db, now),
            "context_lifecycle": inventory(db, now),
            "category_scorecards": performance or [],
            "analyses": counts.get(ANALYSIS, 0),
            "completed": completed,
            "pending": counts.get(TASK, 0) - completed,
            "jobs": display,
            "models": history,
        }
