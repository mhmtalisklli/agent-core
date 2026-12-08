"""Retry useful football evidence reviews on the existing scheduled worker."""

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from pydantic import JsonValue
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from agentcore.contracts import Payload
from agentcore.domains.football.daily.reasoning import TOPICS, Case, Fact, Role, study_batch
from agentcore.domains.football.research.service import Research
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.providers.quota import moment

KIND = "football_ai_backlog"
STATE = "football_ai_job_state"

FOCUS = (
    ("corners", "corners", "width, prior territory and stability across leagues"),
    ("yellow", "yellow_cards", "referee availability, fouls and discipline drift"),
    ("red", "red_cards", "rare events and held-out support"),
    ("shots", "shots", "lineup continuity and whether intensity survives leave-one-league-out"),
    ("target", "shots_on_target", "shot quality versus volume, using only pre-match history"),
    ("first_half", "first_half_goals", "rotation as an alternative explanation for tempo shifts"),
    (
        "goal_error",
        "total_goals",
        "venue baseline versus factor model, and possible calibration drift",
    ),
)


def enqueue(db: Session, archive: Payload, now: datetime) -> None:
    metrics = archive.get("metrics")
    if not isinstance(metrics, dict) or not isinstance(counts := metrics.get("counts"), dict):
        return
    signature = metrics.get("dataset")
    if not isinstance(signature, str):
        return
    for priority, (name, category, question) in enumerate(FOCUS):
        target = counts.get(category)
        if not isinstance(target, dict) or not isinstance(leagues := target.get("by_league"), dict):
            continue
        # Share our gate names and test framework only. Keep restricted input data,
        # example counts, coefficients and source-derived metrics in PostgreSQL.
        reasons = sorted(
            {
                reason
                for row in leagues.values()
                if isinstance(row, dict)
                if isinstance(rejected := row.get("reasons"), list)
                for reason in rejected
                if isinstance(reason, str)
            }
        )
        relationships = target.get("relationships")
        tests: Payload = {}
        for test, relation in TOPICS.items():
            observed = relationships.get(relation) if isinstance(relationships, dict) else None
            tests[test] = {
                "relationship": relation,
                "measured": isinstance(observed, dict)
                and observed.get("status") == "evaluated_exploratory",
            }
        ResearchStore.put(
            db,
            f"football-research-job:v2:{signature}:{name}",
            KIND,
            {
                "state": "pending",
                "priority": priority,
                "attempt": 0,
                "scope": name,
                "ready_at": now.isoformat(),
                "cutoff": now.isoformat(),
                "first_provider": None,
                "fact": {
                    "categories": [category],
                    "question": question,
                    "application_gates": list[JsonValue](reasons),
                    "tests": tests,
                    "verification": "chronological holdout, league transfer and count baseline",
                },
            },
            now,
        )


def states(db: Session) -> dict[str, Payload]:
    jobs: dict[str, Payload] = {}
    for row in db.scalars(
        select(ResearchRow)
        .where(ResearchRow.kind == STATE)
        .order_by(ResearchRow.created_at.desc(), ResearchRow.key.desc())
    ):
        if isinstance(key := row.data.get("job"), str):
            jobs.setdefault(key, row.data)
    return jobs


async def drain(research: Research, owner: UUID, correlation: UUID) -> Payload:
    now = datetime.now(UTC)
    if not research.router or now.astimezone(ZoneInfo("Europe/Istanbul")).hour in {7, 8}:
        return {"completed": 0, "processed": 0}
    processed = completed = 0
    while datetime.now(UTC) < now + timedelta(seconds=65):
        when = datetime.now(UTC)
        with research.repository.sessions.begin() as db:
            db.execute(text("SELECT pg_advisory_xact_lock(913790470)"))
            latest = states(db)
            jobs = db.scalars(
                select(ResearchRow)
                .where(ResearchRow.kind == KIND)
                .order_by(
                    ResearchRow.data["priority"].astext, ResearchRow.created_at, ResearchRow.key
                )
            )
            selected = next(
                (
                    (row.key, data)
                    for row in jobs
                    for data in [row.data | latest.get(row.key, {})]
                    if data["state"] != "completed"
                    and (ready_at := moment(data["ready_at"])) is not None
                    and ready_at <= when
                ),
                None,
            )
            if selected is None:
                break
            key, data = selected
            lease = uuid4().hex[:16]
            ResearchStore.put(
                db,
                f"{key}:lease:{lease}",
                STATE,
                {
                    "job": key,
                    "state": "leased",
                    "lease": lease,
                    "attempt": data["attempt"],
                    "first_provider": data.get("first_provider"),
                    "ready_at": (when + timedelta(minutes=2)).isoformat(),
                },
                when,
            )
        fact = data["fact"]
        cutoff = moment(data["cutoff"])
        assert isinstance(fact, dict) and cutoff is not None
        number = int(str(data["attempt"]))
        first = data.get("first_provider")
        case = Case(1, str(data["scope"]), (Fact(fact),))
        role: Role = "independent" if isinstance(first, str) else "validation"
        result = await study_batch(
            research,
            owner,
            correlation,
            f"{key}:{number}",
            cutoff,
            [case],
            role,
            public=True,
            background=True,
            avoid_provider=first if isinstance(first, str) else None,
        )
        processed += 1
        attempts = result.get("attempts")
        trace = (
            [item for item in attempts if isinstance(item, dict)]
            if isinstance(attempts, list)
            else []
        )
        winning_provider = next(
            (str(item["provider"]) for item in trace if item.get("outcome") == "validated"), None
        )
        success = isinstance(result.get("analysis"), dict) and bool(winning_provider)
        # Only request a second opinion for the highest priority model weaknesses.
        second_opinion = success and first is None and data["priority"] in {0, 1}
        completion = success and not second_opinion
        update: Payload = {
            "job": key,
            "state": "completed" if completion else "pending",
            "attempt": number + 1,
            "ready_at": (when if success else when + timedelta(minutes=10)).isoformat(),
            "last_result": f"{key}:{number}",
            "first_provider": winning_provider if second_opinion else first,
        }
        with research.repository.sessions.begin() as db:
            db.execute(text("SELECT pg_advisory_xact_lock(913790470)"))
            if states(db).get(key, {}).get("lease") == lease:
                ResearchStore.put(db, f"{key}:settled:{number}", STATE, update, datetime.now(UTC))
        completed += int(completion)
    return {"completed": completed, "processed": processed}
