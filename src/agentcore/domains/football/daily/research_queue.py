"""Retry useful football evidence reviews on the existing scheduled worker."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from pydantic import JsonValue
from sqlalchemy import Integer, cast, select, text
from sqlalchemy.orm import Session

from agentcore.contracts import Payload
from agentcore.domains.football.daily.learning_feedback import MIN_FIXTURES, latest_feedback
from agentcore.domains.football.daily.reasoning import (
    ERROR_METHODS,
    TOPICS,
    Case,
    Fact,
    Role,
    study_batch,
)
from agentcore.domains.football.research.service import Research
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.platform.intelligence_transfer import Evidence, Packet
from agentcore.platform.on_demand_review import ReviewJob
from agentcore.platform.standing_review import StandingReview
from agentcore.providers.efficiency import digest
from agentcore.providers.premium_budget import (
    STANDING_EXPERIMENT,
    BudgetRejected,
    financial_rows,
)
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
    ("drift", "total_goals", "changes across seasons, forms and manager regimes"),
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
                "archive_record": f"factor-challenger:{signature}",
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


def enqueue_discovery(db: Session, discovery: Payload, now: datetime) -> None:
    record = discovery.get("run")
    if not isinstance(record, str):
        return
    tests_by_target: dict[str, Payload] = {}
    for group in ("evaluated", "screened"):
        candidates = discovery.get(group)
        if not isinstance(candidates, dict):
            continue
        for key, candidate in candidates.items():
            if not isinstance(candidate, dict) or not isinstance(
                spec := candidate.get("calculation"), dict
            ):
                continue
            target, _, identifier = key.partition(":")
            tests = tests_by_target.setdefault(target, {})
            if group != "evaluated" and (
                candidate.get("status") != "screened_only" or len(tests) >= 5
            ):
                continue
            # The public review sees our calculation design alone. Estimated thresholds,
            # provider data, fitted weights, scores and sample rows stay local.
            tests[f"discovery_{identifier}"] = {
                "calculation": {name: spec.get(name) for name in ("operation", "left", "right")},
                "measured": group == "evaluated",
            }
    signature = record.removeprefix("factor-discovery:")
    for target, tests in tests_by_target.items():
        if len(tests) < 2:
            continue
        ResearchStore.put(
            db,
            f"football-research-job:discovery:{signature}:{target}",
            KIND,
            {
                "state": "pending",
                "priority": 5,
                "attempt": 0,
                "scope": target,
                "ready_at": now.isoformat(),
                "cutoff": now.isoformat(),
                "first_provider": None,
                "archive_record": record,
                "fact": {
                    "categories": [target],
                    "question": "Which candidate should be investigated again as new data arrives?",
                    "tests": tests,
                    "verification": "training residuals, distinct validation and calibration",
                },
            },
            now,
        )


def enqueue_feedback(db: Session, now: datetime) -> None:
    from agentcore.domains.football.research.adaptive_study import TARGETS

    feedback = latest_feedback(db, now)
    if feedback is None or not isinstance(groups := feedback.data.get("groups"), list):
        return
    questions = {category: question for _, category, question in FOCUS}
    for group in groups:
        if not isinstance(group, dict) or group.get("lane") in {
            "reference",
            "count_reference",
            "candidate_reference",
        }:
            continue
        signals = group.get("signals")
        score = group.get("metrics")
        target = group.get("family")
        if (
            not signals
            or not isinstance(target, str)
            or target not in {*TARGETS, *questions, "result"}
            or not isinstance(score, dict)
            or not isinstance(count := score.get("count"), int)
        ):
            continue
        model = group.get("model")
        # A new research request requires a new error mode or material independent support.
        evidence = (model, target, group.get("competition"), signals, count // MIN_FIXTURES)
        key = sha256(repr(evidence).encode()).hexdigest()
        question = questions.get(target, "factor choice, missing features and competition transfer")
        ResearchStore.put(
            db,
            f"football-research-job:feedback:{key}",
            KIND,
            {
                "state": "pending",
                "priority": -1,
                "attempt": 0,
                "scope": target,
                "ready_at": now.isoformat(),
                "cutoff": now.isoformat(),
                "first_provider": None,
                "feedback_record": feedback.key,
                "archive_record": model
                if isinstance(model, str) and model.startswith("factor-challenger:")
                else None,
                "fact": {
                    "categories": [target],
                    "question": f"Design tests of {question}, calibration and distribution fit.",
                    "tests": {
                        name: {"relationship": relation, "measured": False}
                        for name, relation in TOPICS.items()
                    },
                    "verification": "independent prospective matches, chronological holdout, "
                    "factor interactions and season or league transfer",
                },
            },
            now,
        )


def evidence_key(data: Payload) -> str:
    return digest(
        [
            data.get(field)
            for field in (
                "scope",
                "fact",
                "evidence_experiment",
                "archive_record",
                "feedback_record",
            )
        ]
    )


def enqueue_errors(db: Session, now: datetime) -> None:
    from agentcore.domains.football.daily.error_research import EXPERIMENT, FINDING
    from agentcore.domains.football.research.adaptive_study import TARGETS

    recent = db.scalars(
        select(ResearchRow)
        .where(
            ResearchRow.kind == FINDING,
            ResearchRow.created_at >= now - timedelta(days=3),
        )
        .order_by(ResearchRow.created_at.desc())
        .limit(400)
    )
    estimates: set[str] = set()
    for finding in recent:
        target, key = finding.data.get("category"), finding.data.get("experiment")
        if not isinstance(target, str) or target not in TARGETS or not isinstance(key, str):
            continue
        if key in estimates:
            continue
        estimates.add(key)
        experiment = db.get(ResearchRow, key)
        if (
            not experiment
            or experiment.kind != EXPERIMENT
            or experiment.data.get("status") != "measured"
        ):
            continue
        # The remote review receives the method names and question only.
        # Restricted outcomes, samples, coefficients and provider evidence remain local.
        question = next(
            (item[2] for item in FOCUS if item[1] == target), "historical transfer and calibration"
        )
        metrics = experiment.data.get("results")
        if not isinstance(metrics, dict):
            continue
        tests: Payload = {
            name: {"relationship": text, "measured": True}
            for name, text in ERROR_METHODS.items()
            if name in metrics
        }
        if len(tests) < 2:
            continue
        fact: Payload = {
            "categories": [target],
            "question": f"Review the experiment design for {question}.",
            "tests": tests,
        }
        identity = digest([key, target, fact])
        ResearchStore.put(
            db,
            f"football-research-job:error:{identity}",
            KIND,
            {
                "state": "pending",
                "priority": -2,
                "attempt": 0,
                "scope": target,
                "ready_at": now.isoformat(),
                "cutoff": now.isoformat(),
                "first_provider": None,
                "evidence_experiment": key,
                "fact": fact,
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


METHODS = {category: question for _, category, question in FOCUS if category != "total_goals"} | {
    "total_goals": "league and era shift, regularized interactions, and venue calibration",
    "result": "coherent score-grid calibration, shrinkage, and category-level drift",
    "fouls": "definition mismatches, referee effects and match-level overdispersion",
    "red_cards": "rare counts, red-card definitions, and sampling uncertainty",
}
SCOPES = {name: category for name, category, _ in FOCUS}
QUALITY_FAILURES = {
    "invalid_output": "A free review did not meet the structured response contract.",
    "comparison_unverified": "A free review supplied no independently verifiable comparator.",
    "no_progress": "Free reviews repeatedly failed to supply a testable next experiment.",
}


def standing_job(job: Payload, result: Payload) -> ReviewJob | None:
    scope, reason = job.get("scope"), result.get("reason")
    if (
        result.get("state") != "stopped"
        or not isinstance(scope, str)
        or not isinstance(reason, str)
        or reason not in QUALITY_FAILURES
        or (
            reason == "no_progress"
            and (type(result.get("attempt")) is not int or int(str(result["attempt"])) < 2)
        )
    ):
        return None
    category = SCOPES.get(scope, scope)
    if category not in METHODS:
        return None
    # Keep this packet independent of database values, restricted datasets and conversations.
    return ReviewJob(
        evidence_kind="public",
        reason=QUALITY_FAILURES[reason],
        packet=Packet(
            version="transfer-019-v1",
            scope="statistics",
            objective=f"Design one power-aware, falsifiable sequential experiment for {category}.",
            deliverable=(
                "Return an executable experiment specification with chronological splits, "
                "a named active-model comparator, a proper scoring rule, an uncertainty method, "
                "a stopping criterion, and a failure interpretation."
            ),
            facts=(
                Evidence(
                    id="method",
                    statement=METHODS[category],
                    source="AgentCore public methodology",
                ),
                Evidence(
                    id="contract",
                    statement="Identical as-of fixtures, sealed predictions and regulation labels.",
                    source="AgentCore public evaluation policy",
                ),
                Evidence(
                    id="gap",
                    statement=QUALITY_FAILURES[reason],
                    source="Generic free-review quality classification",
                ),
            ),
        ),
    )


async def escalate(research: Research, reviewer: StandingReview, now: datetime) -> Payload:
    with research.repository.sessions() as db:
        latest = states(db)
        visited = {
            row.data["task"]
            for row in financial_rows(db, "reservation", STANDING_EXPERIMENT)
            if row.data["state"] != "cancelled"
        }
        candidates = list(
            db.scalars(
                select(ResearchRow)
                .where(
                    ResearchRow.kind == KIND,
                    ResearchRow.created_at > now - timedelta(days=7),
                )
                .order_by(
                    cast(ResearchRow.data["priority"].astext, Integer),
                    ResearchRow.created_at,
                    ResearchRow.key,
                )
            )
        )
        selected = next(
            (
                (row.key, job)
                for row in candidates
                if (job := standing_job(row.data, latest.get(row.key, {})))
                and f"standing-review-{job.identity()}" not in visited
            ),
            None,
        )
    if selected is None:
        return {}
    key, job = selected
    try:
        result = await reviewer.run(job, objective_identity=job.identity())
    except BudgetRejected as exc:
        return {"state": exc.reason}
    if result.get("dispatched"):
        with research.repository.sessions.begin() as db:
            ResearchStore.put(
                db,
                f"{key}:standing-review",
                "football_standing_review",
                {"job": key, "review": dict(result)},
                datetime.now(UTC),
            )
    return result


async def drain(
    research: Research, owner: UUID, correlation: UUID, *, reviewer: StandingReview | None = None
) -> Payload:
    now = datetime.now(UTC)
    if not research.router or now.astimezone(ZoneInfo("Europe/Istanbul")).hour in {7, 8}:
        return {"completed": 0, "processed": 0}
    premium = await escalate(research, reviewer, now) if reviewer else {}
    if premium.get("dispatched"):
        return {
            "completed": int(premium.get("state") == "validated"),
            "processed": 1,
            "premium": premium,
        }
    processed = completed = 0
    while datetime.now(UTC) < now + timedelta(seconds=65):
        when = datetime.now(UTC)
        with research.repository.sessions.begin() as db:
            db.execute(text("SELECT pg_advisory_xact_lock(913790470)"))
            latest = states(db)
            jobs = list(
                db.scalars(
                    select(ResearchRow)
                    .where(ResearchRow.kind == KIND)
                    .order_by(
                        cast(ResearchRow.data["priority"].astext, Integer),
                        ResearchRow.created_at,
                        ResearchRow.key,
                    )
                )
            )
            prior = {
                evidence_key(row.data): saved
                for row in jobs
                if (saved := latest.get(row.key, {})).get("state") == "completed"
                and saved.get("last_result")
            }
            selected = next(
                (
                    (row.key, data)
                    for row in jobs
                    for data in [row.data | latest.get(row.key, {})]
                    if data["state"] not in {"completed", "stopped", "reused"}
                    and (ready_at := moment(data["ready_at"])) is not None
                    and ready_at <= when
                ),
                None,
            )
            if selected is None:
                break
            key, data = selected
            if reused := prior.get(evidence_key(data)):
                ResearchStore.put(
                    db,
                    f"{key}:reused",
                    STATE,
                    {
                        "job": key,
                        "state": "reused",
                        "reason": "equivalent_evidence",
                        "last_result": reused["last_result"],
                    },
                    when,
                )
                continue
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
        archive_record = data.get("evidence_experiment") or data.get("archive_record")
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
            comparison_record=archive_record if isinstance(archive_record, str) else None,
        )
        processed += 1
        attempts = result.get("attempts")
        trace = (
            [item for item in attempts if isinstance(item, dict)]
            if isinstance(attempts, list)
            else []
        )
        winning_provider = next(
            (
                str(item["provider"])
                for item in trace
                if item.get("outcome") in {"validated", "cache_hit"}
            ),
            None,
        )
        response_validated = isinstance(result.get("analysis"), dict) and bool(winning_provider)
        linked = result.get("compared_findings")
        success = response_validated and type(linked) is int and linked > 0
        # Only request a second opinion for the highest priority model weaknesses.
        second_opinion = success and first is None and data["priority"] in {-2, -1, 0, 1}
        completion = success and not second_opinion
        failure = (
            "comparison_unverified" if response_validated and not success else result.get("status")
        )
        invalid = failure in {"invalid_output", "invalid_request", "no_progress"}
        dispatched = any(
            item.get("inference_requests")
            or item.get("provider") == "ollama"
            and item.get("latency_ms") is not None
            for item in trace
        )
        stopped = not success and (response_validated or invalid or (dispatched and number >= 2))
        update: Payload = {
            "job": key,
            "state": "completed" if completion else "stopped" if stopped else "pending",
            "reason": str(failure) if stopped else None,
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
    return {"completed": completed, "processed": processed} | (
        {"premium": premium} if reviewer else {}
    )
