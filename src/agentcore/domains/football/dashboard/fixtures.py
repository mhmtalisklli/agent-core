from datetime import UTC, date, datetime
from typing import Any, Literal

from pydantic import Field
from sqlalchemy import select, text

from agentcore.dashboard.contracts import PageQuery, Period
from agentcore.dashboard.privacy import clean_url, safe_json
from agentcore.dashboard.read import ReadStore, like, object_of, today, utc_range
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.advanced import labels
from agentcore.domains.football.daily.service import DailyMatch, DailyRun, audited_matches
from agentcore.domains.football.repositories import ObservationRow
from agentcore.domains.football.research.events import actual_goal_event
from agentcore.domains.football.research.features import label
from agentcore.domains.football.research.goal_audit import loss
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
    ), selected AS (
        SELECT DISTINCT ON (s.fixture) s.* FROM snapshots s LEFT JOIN settled o ON
            o.fixture=s.fixture
        WHERE (CAST(:model AS text) IS NULL OR :model='reference' OR
            :model=COALESCE(match->'comparison'->'challenger'->'identity'->>'version',match->>'model')
               OR :model = 'factor-challenger:' ||
                   (match->'comparison'->'challenger'->'identity'->>'artifact'))
          AND (CAST(:category AS text) IS NULL OR
              jsonb_typeof(match->'factor_review'->'categories'->CAST(:category AS text)
                           ->'research_mean')='number'
               OR jsonb_exists(match->'comparison'->'challenger'->'probabilities', :category)
               OR jsonb_exists(match->'probabilities', :category))
        ORDER BY s.fixture, (s.key=COALESCE(o.fact->>'forecast','')) DESC, s.audited DESC,
                 (jsonb_typeof(s.match->'comparison'->'challenger')='object') DESC NULLS LAST,
                 s.created_at DESC, s.key DESC
    ), originals AS (
        SELECT DISTINCT ON (fixture) fixture, key FROM snapshots
        WHERE audited AND jsonb_typeof(match->'probabilities'->'result')='array'
        ORDER BY fixture, created_at, key
    ), conflicts AS (SELECT DISTINCT data->>'fixture' AS fixture FROM football.research
                     WHERE kind='outcome_conflict'),
    cards AS (
      SELECT f.identity AS id, f.competition, f.season, f.observed_at, f.provider,
          CAST(f.payload->>'kickoff' AS timestamptz) AS kickoff,
          CAST(f.payload->>'source_date' AS date) AS source_date,
          f.payload->'home'->>'name' AS home, f.payload->'away'->>'name' AS away,
          f.payload->>'status' AS status,
          f.payload->'result' AS result, f.payload->'statistics' AS statistics,
          s.key AS record, s.created_at AS researched_at, s.cutoff AS cutoff,
          s.mode AS mode, s.audited AS audited, COALESCE(o.fact->>'forecast', originals.key) AS
              original_record,
          o.fact->'score' AS settled_score, o.fact->'half_time' AS settled_half,
          COALESCE(s.match->'comparison'->'challenger'->'identity'->>'version', s.match->>'model')
              AS model,
          CASE WHEN s.match->'comparison'->'challenger'->'identity'->>'artifact' IS NOT NULL
               THEN 'factor-challenger:' ||
                   (s.match->'comparison'->'challenger'->'identity'->>'artifact') END AS artifact,
          s.match->'factor_review'->'categories' AS categories,
          COALESCE(s.match->'comparison'->'challenger'->'probabilities'->'result',
                   s.match->'probabilities'->'result') AS probabilities,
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
        "baseline": comparison.reference.model_dump(mode="json")
        if comparison
        else {"identity": {"version": match.model}, "probabilities": match.probabilities},
        "adaptive": challenger.model_dump(mode="json") if challenger else None,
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


class Fixtures:
    def __init__(self, store: ReadStore, football: FootballService) -> None:
        self.store, self.football = store, football
        self.scope = list(football.enabled)
        self.competitions = {key: item.name for key, item in football.enabled.items()}

    def list(self, opts: FixtureQuery) -> dict[str, Any]:
        start, end = cutoff_params(opts)
        params = opts.model_dump() | {
            "scope": self.scope,
            "start": start,
            "end": end,
            "term": like(opts.q),
            "empty": not opts.q.strip(),
            "offset": opts.offset,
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
        with self.store.snapshot() as db:
            results = (
                db.execute(
                    text(f"""{GRID}
                SELECT id, competition, season, home, away, kickoff, source_date, status,
                    provider, observed_at, result, record, researched_at, cutoff, audited,
                        original_record,
                    settled_score, settled_half, model, artifact, probabilities, evaluation,
                        completeness,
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
        return {
            "items": [{k: v for k, v in row.items() if k != "total"} for row in results],
            "total": total or 0,
            "page": opts.page,
            "size": opts.size,
            "competitions": self.competitions,
        }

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
            confirmed = list(audited_matches(db, now, key))
            known = {run.record_key for run, _ in confirmed}
            snapshots = list(
                db.scalars(
                    select(ResearchRow)
                    .where(
                        ResearchRow.kind.in_(("daily_football", "daily_prospective_test")),
                        ResearchRow.data["rows"].contains([{"fixture": key}]),
                    )
                    .order_by(ResearchRow.created_at, ResearchRow.key)
                    .limit(60)
                )
            )
            outcomes = (
                db.execute(
                    text(f"""
                SELECT * FROM ({OUTCOMES}) o WHERE fact->>'fixture'=:key
                ORDER BY CAST(fact->>'forecast_at' AS timestamptz), key LIMIT 10
            """),
                    {"key": key},
                )
                .mappings()
                .all()
            )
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
                snapshot_row(run, entry, record.key in known)
                for entry in run.rows
                if entry.fixture == key
            )
        official = outcomes[0]["fact"] if outcomes else None
        original = next(
            (item for item in stored if official and item["record"] == official["forecast"]), None
        )
        if original is None:
            original = next(
                (item for item in stored if item["audited"] and not item["abstention"]), None
            )
        observations = self.football.enriched_match(key, now)
        stats = object_of(observations.get("stats"))
        observed = (
            labels(stats.get("data"), competition=fixture.competition)
            if (stats.get("phase") == "post_match" and stats.get("status") == "observed")
            else {}
        )
        observed_score = label(fixture)
        evaluations = []
        if official:
            matched = next(
                (match for run, match in confirmed if run.record_key == official["forecast"]), None
            )
            if matched and matched.comparison and (adaptive := matched.comparison.challenger):
                for name, definition in adaptive.definitions.items():
                    if name not in adaptive.probabilities:
                        continue
                    actual = actual_goal_event(definition, *official["score"])
                    values = adaptive.probabilities[name]
                    predicted = max(range(len(values)), key=values.__getitem__)
                    evaluations.append(
                        {
                            "event": name,
                            "actual": actual,
                            "predicted": predicted,
                            "correct": predicted == actual,
                            "loss": loss(values, actual),
                            "reference_loss": loss(
                                matched.comparison.reference.probabilities[name], actual
                            ),
                        }
                    )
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
            "snapshots": stored,
            "settled": safe_json(official),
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
