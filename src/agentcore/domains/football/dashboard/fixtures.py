from collections.abc import Sequence
from datetime import UTC, date, datetime
from typing import Any, Literal

from pydantic import Field
from sqlalchemy import select, text
from sqlalchemy.engine import RowMapping
from sqlalchemy.orm import Session

from agentcore.dashboard.contracts import PageQuery, Period
from agentcore.dashboard.privacy import clean_url, safe_json
from agentcore.dashboard.read import ReadStore, like, object_of, today, utc_range
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.advanced import labels
from agentcore.domains.football.daily.evaluation import (
    KIND,
    RECOVERY_KIND,
    Outcome,
    Settlement,
    collect_outcome,
    current_evaluations,
)
from agentcore.domains.football.daily.forecast_reports import available_reports
from agentcore.domains.football.daily.historical_recovery import MANIFEST
from agentcore.domains.football.daily.outcomes import SettledForecast
from agentcore.domains.football.daily.service import DailyMatch, DailyRun, audited_matches
from agentcore.domains.football.dashboard.fixture_board import board, prediction_values
from agentcore.domains.football.dashboard.forecasts import (
    evaluate_events,
    evaluate_result,
    goal_mean,
)
from agentcore.domains.football.dashboard.research_results import Measurements, ResultReader
from agentcore.domains.football.dashboard.unified import latest as latest_unified
from agentcore.domains.football.repositories import ObservationRow
from agentcore.domains.football.research.context_lifecycle import SHADOW
from agentcore.domains.football.research.context_runtime import Probe
from agentcore.domains.football.research.features import label
from agentcore.domains.football.research.store import ResearchRow
from agentcore.domains.football.services import FootballService
from agentcore.services.runs import NotFound


class FixtureQuery(PageQuery, Period):
    view: Literal["today", "yesterday", "all"] = "today"
    competition: str | None = Field(default=None, max_length=64)
    season: str | None = Field(default=None, max_length=7)
    state: str | None = Field(default=None, max_length=32)
    evaluation: str | None = Field(default=None, max_length=32)
    model: str | None = Field(default=None, max_length=160)
    category: str | None = Field(default=None, max_length=80)
    completeness: Literal["complete", "partial", "missing"] | None = None


CURRENT = """
    SELECT DISTINCT ON (identity) identity, revision, competition, season, observed_at, provider,
        payload
    FROM football.observations
    WHERE competition = ANY(:scope)
      AND (CAST(:competition AS text) IS NULL OR competition=:competition)
      AND (CAST(:season AS text) IS NULL OR season=:season)
    ORDER BY identity, revision DESC
"""
OUTCOMES = """
    SELECT key, kind, created_at,
           CASE WHEN kind='daily_outcome_correction' THEN data->'settlement' ELSE data END AS fact
    FROM football.research WHERE kind IN ('daily_outcome', 'daily_outcome_correction')
        AND created_at <= CURRENT_TIMESTAMP
"""

GRID = f"""
    WITH fixtures AS ({CURRENT}),
    outcomes AS ({OUTCOMES}),
    settled AS (SELECT DISTINCT ON (fact->>'fixture') fact->>'fixture' AS fixture, fact
        FROM outcomes ORDER BY fact->>'fixture', CAST(fact->>'forecast_at' AS timestamptz), key),
    snapshots AS (
        SELECT r.key, r.created_at, r.data->>'start' AS cutoff, r.data->>'mode' AS mode,
               item.value->>'fixture' AS fixture, item.value AS match,
               EXISTS (SELECT 1 FROM football.research audit WHERE kind='daily_audit'
                   AND audit.data->>'record_key'=r.key
                   AND jsonb_exists(audit.data->'passed', item.value->>'fixture'))
               AND NOT EXISTS (SELECT 1 FROM football.research audit WHERE kind='daily_audit'
                   AND audit.data->>'record_key'=r.key
                   AND jsonb_exists(audit.data->'flags', item.value->>'fixture')) AS audited
        FROM football.research r
        CROSS JOIN LATERAL jsonb_array_elements(r.data->'rows') item
        WHERE r.kind IN ('daily_football','daily_prospective_test')
          AND (item.value->>'abstention' IS NOT NULL OR
               r.created_at < CAST(item.value->>'kickoff' AS timestamptz))
    ), originals AS (
        SELECT DISTINCT ON (fixture) fixture, key FROM snapshots
        WHERE audited AND jsonb_typeof(match->'probabilities'->'result')='array'
        ORDER BY fixture, created_at, key
    ), selected AS (
        SELECT DISTINCT ON (s.fixture) s.* FROM snapshots s
        JOIN fixtures f ON f.identity=s.fixture
        LEFT JOIN settled o ON o.fixture=s.fixture
        LEFT JOIN originals first ON first.fixture=s.fixture
        WHERE (o.fixture IS NULL OR s.key=o.fact->>'forecast')
          AND (o.fixture IS NOT NULL OR f.payload->>'status'<>'finished'
               OR first.key IS NULL OR s.key=first.key)
          AND (CAST(:model AS text) IS NULL OR :model='reference' OR
            :model=COALESCE(match->'comparison'->'challenger'->'identity'->>'version',match->>'model')
               OR :model=match->'comparison'->'reference'->'identity'->>'version'
               OR :model=match->'factor_review'->'categories'->'result'->>'model'
               OR :model = 'factor-challenger:' ||
                   COALESCE(match->'comparison'->'challenger'->'identity'->>'artifact',
                            match->'factor_review'->>'dataset'))
          AND (CAST(:category AS text) IS NULL OR
              jsonb_typeof(match->'factor_review'->'categories'->CAST(:category AS text)
                           ->'research_mean')='number'
               OR jsonb_typeof(match->'factor_review'->'categories'->CAST(:family AS text)
                        ->'thresholds_at_least'->CAST(:minimum AS text))='number'
               OR jsonb_exists(match->'factor_review'->'period_probabilities', :category)
               OR jsonb_exists(match->'factor_review'->'joint_goals', :category)
               OR jsonb_exists(match->'comparison'->'challenger'->'probabilities', :category)
               OR jsonb_exists(match->'comparison'->'reference'->'probabilities', :category)
               OR match->'count_forecasts' @>
                   jsonb_build_array(jsonb_build_object('category', CAST(:category AS text)))
               OR jsonb_exists(match->'probabilities', :category))
        ORDER BY s.fixture, s.audited DESC,
                 (jsonb_typeof(s.match->'comparison'->'challenger')='object') DESC NULLS LAST,
                 s.created_at DESC, s.key DESC
    ), conflicts AS (
        SELECT data->>'fixture' AS fixture, MAX(created_at) AS created_at
        FROM football.research WHERE kind='outcome_conflict' AND created_at <= CURRENT_TIMESTAMP
        GROUP BY data->>'fixture'
    ),
    cards AS (
      SELECT f.identity AS id, f.competition, f.season, f.observed_at, f.provider,
          CAST(f.payload->>'kickoff' AS timestamptz) AS kickoff,
          CAST(f.payload->>'source_date' AS date) AS source_date,
          f.payload->'home'->>'name' AS home, f.payload->'away'->>'name' AS away,
          f.payload->>'status' AS status,
          f.payload->'result' AS result, f.payload->'statistics' AS statistics,
          f.payload AS canonical,
          s.key AS record, s.created_at AS researched_at, s.cutoff AS cutoff,
          s.mode AS mode, s.audited AS audited, COALESCE(o.fact->>'forecast', originals.key) AS
              original_record,
          o.fact->'score' AS settled_score, o.fact->'half_time' AS settled_half,
          CAST(o.fact->>'kickoff' AS timestamptz) AS settled_kickoff,
          conflicts.created_at AS score_conflict,
          COALESCE(s.match->'comparison'->'challenger'->'identity'->>'version',
               CASE WHEN o.fact IS NULL AND
                   jsonb_typeof(s.match->'factor_review'->'joint_goals'->'result')='array'
                   THEN s.match->'factor_review'->'categories'->'result'->>'model' END,
               s.match->>'model') AS model,
          CASE WHEN s.match->'comparison'->'challenger'->'identity'->>'artifact' IS NOT NULL
               THEN 'factor-challenger:' ||
                   (s.match->'comparison'->'challenger'->'identity'->>'artifact') END AS artifact,
          COALESCE(s.match->'comparison'->'challenger'->'probabilities',
                   CASE WHEN o.fact IS NULL AND
                       jsonb_typeof(s.match->'factor_review'->'joint_goals'->'result')='array'
                       THEN s.match->'factor_review'->'joint_goals' END,
                   s.match->'comparison'->'reference'->'probabilities',
                   s.match->'probabilities') AS stored_probabilities,
          COALESCE(s.match->'comparison'->'challenger'->>'status',
                   CASE WHEN o.fact IS NULL AND
                       jsonb_typeof(s.match->'factor_review'->'joint_goals'->'result')='array'
                       THEN 'research' END,
                   s.match->'comparison'->'reference'->>'status', 'reference') AS model_status,
          jsonb_strip_nulls(jsonb_build_object(
              'corners', s.match->'factor_review'->'categories'->'corners'->'research_mean',
              'yellow_cards', s.match->'factor_review'->'categories'->'yellow_cards'
                   ->'research_mean',
              'red_cards', s.match->'factor_review'->'categories'->'red_cards'->'research_mean'
          )) AS count_preview,
          s.match->>'abstention' AS abstention,
          s.match->'conclusion'->>'text' AS conclusion_text,
          s.match->'conclusion'->'probability' AS conclusion_probability,
          s.match->'conclusion'->>'reason' AS conclusion_reason,
          CASE WHEN o.fact IS NOT NULL THEN 'settled'
               WHEN conflicts.fixture IS NOT NULL THEN 'quarantined'
               WHEN s.match->>'abstention' IS NOT NULL THEN 'abstained'
               WHEN s.key IS NOT NULL THEN 'pending' ELSE 'unavailable' END AS evaluation,
          CASE WHEN f.payload->>'kickoff' IS NULL THEN 'missing'
               WHEN jsonb_typeof(f.payload->'result')='object'
                AND jsonb_typeof(f.payload->'result'->'half_time')='array' THEN 'complete'
               ELSE 'partial' END AS completeness
      FROM fixtures f
      LEFT JOIN settled o ON o.fixture=f.identity
      LEFT JOIN originals ON originals.fixture=f.identity
      LEFT JOIN conflicts ON conflicts.fixture=f.identity
      LEFT JOIN selected s ON s.fixture=f.identity
    )
"""

MATCH_FILTER = """
    WHERE (CAST(:start AS date) IS NULL OR COALESCE(CAST(kickoff AT TIME ZONE 'Europe/Istanbul' AS
        date), source_date) >= :start)
      AND (CAST(:end AS date) IS NULL OR COALESCE(CAST(kickoff AT TIME ZONE 'Europe/Istanbul' AS
          date), source_date) <= :end)
      AND (CAST(:state AS text) IS NULL OR status=:state)
      AND (CAST(:evaluation AS text) IS NULL OR evaluation=:evaluation)
      AND (CAST(:completeness AS text) IS NULL OR completeness=:completeness)
      AND (CAST(:model AS text) IS NULL OR record IS NOT NULL)
      AND (CAST(:category AS text) IS NULL OR record IS NOT NULL)
      AND (:empty OR home ILIKE :term OR away ILIKE :term OR competition ILIKE :term)
"""

PAGE_ORIGINALS = f"""
    WITH wanted AS (
        SELECT * FROM unnest(CAST(:fixtures AS text[]), CAST(:kickoffs AS timestamptz[]))
            AS wanted(fixture, kickoff)
    )
    SELECT DISTINCT ON (w.fixture) w.fixture, r.key, m.value AS match
    FROM football.research r
    CROSS JOIN LATERAL jsonb_array_elements(r.data->'rows') m
    JOIN wanted w ON w.fixture=m.value->>'fixture'
        AND w.kickoff=CAST(m.value->>'kickoff' AS timestamptz)
    WHERE r.kind IN ('daily_football','daily_prospective_test')
      AND r.created_at <= :now AND r.created_at < w.kickoff
      AND CAST(r.data->>'start' AS timestamptz) < w.kickoff
      AND m.value->>'abstention' IS NULL
      AND jsonb_typeof(m.value->'probabilities'->'result')='array'
      AND (
        (EXISTS (
            SELECT 1 FROM football.research proof
            WHERE proof.kind='daily_audit' AND proof.data->>'record_key'=r.key
              AND proof.created_at <= :now AND jsonb_exists(proof.data->'passed', w.fixture)
        ) AND NOT EXISTS (
            SELECT 1 FROM football.research proof
            WHERE proof.kind='daily_audit' AND proof.data->>'record_key'=r.key
              AND proof.created_at <= :now AND jsonb_exists(proof.data->'flags', w.fixture)
        ))
        OR EXISTS (
            SELECT 1 FROM football.research proof
            WHERE proof.kind='{MANIFEST}' AND proof.data->>'forecast'=r.key
              AND proof.created_at <= :now AND jsonb_exists(proof.data->'eligible', w.fixture)
        )
      )
    ORDER BY w.fixture, r.created_at, r.key
"""


def cutoff_params(opts: FixtureQuery) -> tuple[date | None, date | None]:
    from datetime import timedelta

    if opts.view == "all":
        return opts.start, opts.end
    day = today() - timedelta(days=opts.view == "yesterday")
    return day, day


def snapshot_row(run: DailyRun, match: DailyMatch, verified: bool) -> dict[str, Any]:
    comparison = match.comparison
    challenger = comparison.challenger if comparison else None
    factor_review = match.factor_review
    consumed = {}
    if factor_review:
        observed = factor_review.vector.measures
        for target, details in factor_review.categories.items():
            if details.research_mean is None:
                continue
            consumed[target] = {
                "model": details.model,
                "mean": details.research_mean,
                "reference_mean": details.reference_mean,
                "thresholds": details.thresholds_at_least,
                "observed": {
                    name: observed[name].model_dump(mode="json")
                    for name in details.experiment_features
                    if name in observed
                },
                "missing": details.experiment_missing_indicators,
            }
    return {
        "record": run.record_key,
        "created_at": run.created_at,
        "cutoff": run.start,
        "mode": run.mode,
        "audited": verified,
        "abstention": match.abstention,
        "calendar_pressure": match.calendar_pressure.model_dump(mode="json")
        if match.calendar_pressure
        else None,
        "active_context_models": match.context_models,
        "baseline": comparison.reference.model_dump(mode="json")
        if comparison
        else {
            "identity": {"version": match.model},
            "status": "reference",
            "probabilities": match.probabilities,
        },
        "adaptive": challenger.model_dump(mode="json") if challenger else None,
        "missing_adaptive": comparison.missing_challenger if comparison else None,
        "category_reviews": {
            name: value.model_dump(
                mode="json",
                include={
                    "model",
                    "research_mean",
                    "reference_mean",
                    "validation",
                    "thresholds_at_least",
                },
            )
            for name, value in factor_review.categories.items()
        }
        if factor_review
        else {},
        "joint_goals": factor_review.joint_goals if factor_review else {},
        "period_probabilities": factor_review.period_probabilities if factor_review else {},
        "reconciled_means": factor_review.reconciled_means if factor_review else {},
        "count_forecasts": [value.model_dump(mode="json") for value in match.count_forecasts],
        "conclusion": safe_json(match.conclusion.model_dump(mode="json"))
        if match.conclusion
        else None,
        "factors": {
            name: value.model_dump(mode="json") for name, value in factor_review.factors.items()
        }
        if factor_review
        else {},
        "consumed": consumed,
        "contributions": [safe_json(item.model_dump(mode="json")) for item in match.contributions],
        "context": [safe_json(item.model_dump(mode="json")) for item in match.factors],
        "scenario": safe_json(match.scenario.model_dump(mode="json")) if match.scenario else None,
        "warnings": run.audit.get(match.fixture, []),
    }


def page_originals(
    db: Session, rows: Sequence[RowMapping], now: datetime
) -> dict[str, tuple[str, DailyMatch]]:
    scheduled = {row["id"]: row["kickoff"] for row in rows if row["kickoff"]}
    if not scheduled:
        return {}
    proofs = db.execute(
        text(PAGE_ORIGINALS),
        {"fixtures": list(scheduled), "kickoffs": list(scheduled.values()), "now": now},
    ).mappings()
    return {
        proof["fixture"]: (proof["key"], DailyMatch.model_validate(proof["match"]))
        for proof in proofs
    }


def page_outcomes(
    db: Session, rows: Sequence[RowMapping], original_keys: dict[str, str], now: datetime
) -> dict[str, Outcome]:
    finished = {
        row["id"]: row
        for row in rows
        if row["status"] == "finished" and row["kickoff"] and row["kickoff"] < now
    }
    if not finished:
        return {}
    settled_keys = {
        fixture: original_keys[fixture] for fixture in finished if fixture in original_keys
    }
    outcomes: dict[str, Outcome] = {}
    if settled_keys:
        proofs = db.execute(
            text("""
                WITH wanted AS (
                    SELECT * FROM unnest(CAST(:fixtures AS text[]), CAST(:forecasts AS text[]))
                        AS wanted(fixture, forecast)
                )
                SELECT DISTINCT ON (w.fixture) w.fixture, r.created_at,
                    CAST(r.data->>'kickoff' AS timestamptz) AS kickoff, r.data->'outcome' AS outcome
                FROM football.research r JOIN wanted w
                    ON r.data->>'fixture'=w.fixture AND r.data->>'forecast'=w.forecast
                WHERE r.kind IN (:evaluated, :recovered) AND r.created_at <= :now
                ORDER BY w.fixture, r.created_at DESC,
                    COALESCE(CAST(r.data->>'revision' AS integer),0) DESC, r.key DESC
            """),
            {
                "evaluated": KIND,
                "recovered": RECOVERY_KIND,
                "now": now,
                "fixtures": list(settled_keys),
                "forecasts": list(settled_keys.values()),
            },
        ).mappings()
        for proof in proofs:
            row = finished[proof["fixture"]]
            if proof["kickoff"] != row["kickoff"]:
                continue
            conflict = row["score_conflict"]
            if not conflict or proof["created_at"] > conflict:
                outcomes[proof["fixture"]] = Outcome.model_validate(proof["outcome"])
    for key, row in finished.items():
        if key in outcomes:
            continue
        # A still-current canonical regulation result is usable even without a model record.
        fixture = Fixture.model_validate(row["canonical"])
        outcome = collect_outcome(fixture, row["kickoff"], now, {}, conflict=row["score_conflict"])
        if outcome.state == "settled":
            score = row["settled_score"]
            if score is None or (
                tuple(score) == outcome.score and row["settled_kickoff"] == row["kickoff"]
            ):
                outcomes[key] = outcome
    return outcomes


class Fixtures:
    def __init__(self, store: ReadStore, football: FootballService) -> None:
        self.store, self.football = store, football
        self.scope = list(football.enabled)
        self.competitions = {key: item.name for key, item in football.enabled.items()}

    def list(self, opts: FixtureQuery) -> dict[str, Any]:
        start, end = cutoff_params(opts)
        family, _, minimum = (opts.category or "").rpartition("_at_least_")
        params = opts.model_dump() | {
            "scope": self.scope,
            "start": start,
            "end": end,
            "term": like(opts.q),
            "empty": not opts.q.strip(),
            "offset": opts.offset,
            "family": family,
            "minimum": minimum,
        }
        column = {
            "competition": "competition",
            "home": "home",
            "away": "away",
            "evaluation": "evaluation",
            "status": "status",
            "research": "researched_at",
        }.get(opts.sort, "kickoff")
        order = "ASC" if opts.direction == "asc" else "DESC"
        now = datetime.now(UTC)
        with self.store.snapshot() as db:
            results = (
                db.execute(
                    text(f"""{GRID}
                SELECT id, competition, season, home, away, kickoff, source_date, status,
                    provider, observed_at, result, canonical, record, researched_at, cutoff,
                    audited, original_record, score_conflict,
                    settled_score, settled_half, settled_kickoff, model, artifact,
                    stored_probabilities->'result' AS probabilities,
                    stored_probabilities->'home_goals' AS home_goals,
                    stored_probabilities->'away_goals' AS away_goals,
                    stored_probabilities->'both_score'->1 AS both_score,
                    evaluation, completeness, model_status, abstention, count_preview,
                    conclusion_text, conclusion_probability, conclusion_reason,
                    count(*) OVER () AS total
                FROM cards {MATCH_FILTER}
                ORDER BY {column} {order} NULLS LAST, id LIMIT :size OFFSET :offset
            """),
                    params,
                )
                .mappings()
                .all()
            )
            total = (
                results[0]["total"]
                if results
                else db.scalar(text(f"{GRID} SELECT count(*) FROM cards {MATCH_FILTER}"), params)
                if opts.offset
                else 0
            )
            originals = page_originals(db, results, now)
            outcomes = page_outcomes(
                db, results, {fixture: original[0] for fixture, original in originals.items()}, now
            )
            unified = (
                latest_unified(
                    db,
                    {
                        item["id"]: item["kickoff"]
                        for item in results
                        if item["kickoff"]
                        and item["kickoff"] > now
                        and item["status"] in {"scheduled", "listed"}
                    },
                    now,
                )
                if not (opts.model or opts.category)
                else {}
            )
        items = []
        for row in results:
            item = dict(row)
            item.pop("total")
            item["expected_home_goals"] = goal_mean(item.pop("home_goals"))
            item["expected_away_goals"] = goal_mean(item.pop("away_goals"))
            item["conclusion_text"] = safe_json(item["conclusion_text"])
            item.pop("settled_kickoff")
            item.pop("canonical")
            item.pop("score_conflict")
            item["frozen_record"], forecast = originals.get(row["id"], (None, None))
            probabilities, counts = prediction_values(forecast)
            item["board"] = board(probabilities, counts, outcomes.get(row["id"])).model_dump(
                mode="json"
            )
            actual = row["settled_score"]
            item["result_evaluation"] = (
                evaluate_result(row["probabilities"], (actual[0], actual[1])) if actual else None
            )
            candidate = unified.get(row["id"])
            item["unified"] = candidate.preview() if candidate else None
            items.append(item)
        return {
            "items": items,
            "total": total or 0,
            "page": opts.page,
            "size": opts.size,
            "competitions": self.competitions,
        }

    def research(self, fixture: str, record: str) -> Measurements:
        now = datetime.now(UTC)
        with self.store.snapshot() as db:
            saved = db.get(ResearchRow, record)
            if saved is None or saved.kind not in {
                "daily_football",
                "daily_prospective_test",
                "context_validation_preview",
            }:
                raise NotFound("Research record not found")
            run = DailyRun.model_validate(saved.data)
            match = next(
                (
                    item
                    for item in run.rows
                    if item.fixture == fixture and item.competition in self.scope
                ),
                None,
            )
            if match is None or (
                not match.abstention and (not match.kickoff or run.created_at >= match.kickoff)
            ):
                raise NotFound("Pre-match research record not found")
            reader = ResultReader(db, match, run.start, run.event_registry)
            values = reader.read()
            if saved.kind == "context_validation_preview":
                frozen = db.scalar(
                    select(ResearchRow)
                    .where(
                        ResearchRow.kind == SHADOW,
                        ResearchRow.data["forecast_record"].astext == record,
                        ResearchRow.data["fixture"].astext == fixture,
                    )
                    .limit(1)
                )
                if frozen:
                    try:
                        candidate = Probe.model_validate(frozen.data)
                        if candidate.seal == candidate.digest() and candidate.key() == frozen.key:
                            values = values.model_copy(
                                update={
                                    "outputs": [*values.outputs, *reader.context_shadow(candidate)]
                                }
                            )
                    except ValueError:
                        pass
            evaluation = next(
                iter(current_evaluations(db, fixture=fixture, forecast=record, as_of=now)), None
            ) or next(
                iter(
                    current_evaluations(
                        db, fixture=fixture, forecast=record, as_of=now, recovery=True
                    )
                ),
                None,
            )
            return values.model_copy(
                update={
                    "settlement": Settlement.model_validate(evaluation.data) if evaluation else None
                }
            )

    def detail(self, key: str) -> dict[str, Any]:
        now = datetime.now(UTC)
        with self.store.snapshot() as db:
            row = db.scalar(
                select(ObservationRow)
                .where(
                    ObservationRow.identity == key,
                    ObservationRow.competition.in_(self.scope),
                )
                .order_by(ObservationRow.revision.desc())
                .limit(1)
            )
            if row is None:
                raise NotFound("Fixture not found")
            fixture = Fixture.model_validate(row.payload)
            candidate = latest_unified(db, {key: fixture.kickoff}, now).get(key)
            unified = (
                {
                    "created_at": candidate.created_at,
                    "cutoff": candidate.cutoff,
                    "version": candidate.version,
                    "upcoming": fixture.kickoff is not None
                    and fixture.kickoff > now
                    and fixture.status in {"scheduled", "listed"},
                    "measurements": candidate.measurements(db, now).model_dump(mode="json"),
                }
                if candidate
                else None
            )
            reports = available_reports(db, key)
            confirmed = {run.record_key: match for run, match in audited_matches(db, now, key)}
            outcome = db.scalar(
                text(f"""
                SELECT fact FROM ({OUTCOMES}) o WHERE fact->>'fixture'=:key
                ORDER BY CAST(fact->>'forecast_at' AS timestamptz), key LIMIT 1
                """),
                {"key": key},
            )
            official = SettledForecast.model_validate(outcome) if outcome else None
            original_key = (
                official.forecast
                if official
                else next(
                    (record for record, match in confirmed.items() if match.probabilities), None
                )
            )
            snapshots = list(
                db.scalars(
                    select(ResearchRow)
                    .where(
                        ResearchRow.kind.in_(
                            (
                                "daily_football",
                                "daily_prospective_test",
                                "context_validation_preview",
                            )
                        ),
                        ResearchRow.data["rows"].contains([{"fixture": key}]),
                    )
                    .order_by(
                        ResearchRow.key != (original_key or ""),
                        ResearchRow.created_at,
                        ResearchRow.key,
                    )
                    .limit(60)
                )
            )
            previews = {row.key for row in snapshots if row.kind == "context_validation_preview"}
            audited_previews: set[str] = set()
            rejected_previews: set[str] = set()
            if previews:
                for proof in db.scalars(
                    select(ResearchRow).where(
                        ResearchRow.kind == "daily_audit",
                        ResearchRow.created_at <= now,
                        ResearchRow.data["record_key"].astext.in_(previews),
                    )
                ):
                    marker = str(proof.data.get("record_key"))
                    passed, flags = proof.data.get("passed"), proof.data.get("flags")
                    if isinstance(passed, list) and key in passed:
                        audited_previews.add(marker)
                    if isinstance(flags, dict) and key in flags:
                        rejected_previews.add(marker)
            audited_previews.difference_update(rejected_previews)
            learning = (
                db.execute(
                    text("""
                SELECT key, kind, created_at, data->>'status' AS status
                FROM football.research WHERE data->>'fixture'=:key
                  AND kind IN
                      ('outcome_conflict','fixture_recovery','reconciliation','daily_research_outcome')
                ORDER BY created_at DESC LIMIT 25
            """),
                    {"key": key},
                )
                .mappings()
                .all()
            )
        stored: list[dict[str, Any]] = []
        for record in snapshots:
            run = DailyRun.model_validate(record.data)
            run = run.model_copy(update={"record_key": record.key})
            stored.extend(
                snapshot_row(
                    run,
                    entry,
                    record.key in confirmed or record.key in audited_previews,
                )
                | {"context_experiment": record.kind == "context_validation_preview"}
                for entry in run.rows
                if entry.fixture == key
                and (entry.abstention or (entry.kickoff and run.created_at < entry.kickoff))
            )
        stored.sort(key=lambda item: (item["created_at"], item["record"]))
        original = next((item for item in stored if item["record"] == original_key), None)
        displayed = original if official or fixture.status == "finished" else None
        if displayed is None and not official:
            displayed = max(
                (item for item in stored if not item["context_experiment"]),
                key=lambda item: (
                    item["audited"],
                    item["adaptive"] is not None,
                    item["created_at"],
                    item["record"],
                ),
                default=None,
            )
        observations = self.football.enriched_match(key, now)
        stats = object_of(observations.get("stats"))
        observed = (
            labels(stats.get("data"), fixture=fixture)
            if (stats.get("phase") == "post_match" and stats.get("status") == "observed")
            else {}
        )
        observed_score = label(fixture)
        matched = confirmed.get(official.forecast) if official else None
        evaluations = evaluate_events(matched, official.score) if matched and official else []
        data = fixture.model_dump(mode="json")
        for source in (
            data["source"],
            data.get("corroboration"),
            *data.get("field_sources", {}).values(),
        ):
            if source:
                source["url"] = clean_url(source["url"])
        return {
            "id": key,
            "fixture": data,
            "competition_name": self.competitions.get(fixture.competition),
            "original": original,
            "display_record": displayed["record"] if displayed else None,
            "unified": unified,
            "snapshots": stored,
            "reported_snapshots": sorted({item.forecast for item in reports}),
            "settled": safe_json(official.model_dump(mode="json")) if official else None,
            "observed_statistics": observed,
            "observed_score": observed_score,
            "evidence": {
                name: {
                    key: item.get(key) for key in ("phase", "status", "available_at", "provider")
                }
                for name, item in observations.items()
            },
            "evaluations": evaluations,
            "learning": [dict(item) for item in learning],
        }

    def canonical_total(self, period: Period | None = None, competition: str | None = None) -> int:
        start, end = utc_range(period or Period())
        with self.store.snapshot() as db:
            return int(
                db.scalar(
                    text(f"""
                SELECT count(*) FROM ({CURRENT}) f
                WHERE (CAST(:start AS timestamptz) IS NULL OR
                    COALESCE(CAST(payload->>'kickoff' AS timestamptz),
                        CAST(payload->>'source_date' AS date) AT TIME ZONE 'Europe/Istanbul') >=
                            :start)
                  AND (CAST(:end AS timestamptz) IS NULL OR
                    COALESCE(CAST(payload->>'kickoff' AS timestamptz),
                        CAST(payload->>'source_date' AS date) AT TIME ZONE 'Europe/Istanbul') <
                            :end)
            """),
                    {
                        "scope": self.scope,
                        "competition": competition,
                        "season": None,
                        "start": start,
                        "end": end,
                    },
                )
                or 0
            )
