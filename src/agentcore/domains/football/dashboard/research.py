from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

from pydantic import Field
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from agentcore.dashboard.contracts import Page, PageQuery
from agentcore.dashboard.privacy import safe_json
from agentcore.dashboard.read import ReadStore, like, object_of, slice_of
from agentcore.domains.football.daily.count_lifecycle import available
from agentcore.domains.football.research.events import REFERENCE, Registry
from agentcore.domains.football.research.factor_discovery import validated_factors
from agentcore.domains.football.research.factor_models import ADAPTIVE_MODEL_VERSION
from agentcore.domains.football.research.factor_registry import factor_entries
from agentcore.domains.football.research.store import ResearchRow
from agentcore.services.runs import NotFound


class FactorQuery(PageQuery):
    model: str | None = Field(default=None, max_length=160)
    target: str = Field(default="home_goals", max_length=80)
    state: str | None = Field(default=None, max_length=32)
    competition: str | None = Field(default=None, max_length=64)


class DiscoveryQuery(PageQuery):
    target: str | None = Field(default=None, max_length=80)
    state: str | None = Field(default=None, max_length=64)
    study: str | None = Field(default=None, max_length=160)


def latest(db: Session, *kinds: str) -> ResearchRow | None:
    return db.scalar(
        select(ResearchRow)
        .where(ResearchRow.kind.in_(kinds))
        .order_by(ResearchRow.created_at.desc(), ResearchRow.key.desc())
        .limit(1)
    )


def get_matrix(db: Session, key: str | None) -> ResearchRow | None:
    if key is None:
        return latest(db, "factor_accountability")
    item = db.get(ResearchRow, key)
    if item and item.kind == "factor_accountability":
        return item
    if item and item.kind == "factor_challenger":
        matrix = object_of(item.data.get("metrics")).get("accountability_record")
        if isinstance(matrix, str):
            return db.get(ResearchRow, matrix)
    raise NotFound("Factor matrix not found")


def target_meta(target: dict[str, Any]) -> dict[str, Any]:
    return {
        key: target.get(key)
        for key in (
            "registered_groups",
            "available_groups",
            "consumed_groups",
            "numeric_columns",
            "method",
        )
    }


def evidence_counts(columns: dict[str, Any]) -> tuple[int | None, int | None]:
    observed = [
        item["historical_observations"]
        for item in columns.values()
        if isinstance(item.get("historical_observations"), int)
    ]
    missing = [
        item["missing_observations"]
        for item in columns.values()
        if isinstance(item.get("missing_observations"), int)
    ]
    # Columns overlap in fixtures. The maximum reports best-covered input, not a sum of matches.
    return max(observed, default=None), min(missing, default=None)


def summarize_factor(
    factor: dict[str, Any], target: dict[str, Any], competition: str | None
) -> dict[str, Any]:
    columns = object_of(target.get("columns"))
    measured = object_of(target.get("uncertainty"))
    observed, missing = evidence_counts(columns)
    return factor | {
        "available": target.get("available"),
        "consumed": target.get("consumed"),
        "features": len(columns),
        "learned_columns": sum(bool(row.get("learned")) for row in columns.values()),
        "observed": observed,
        "missing": missing,
        "loss_delta": measured.get("neutralization_loss_delta"),
        "interval": measured.get("paired_week_interval"),
        "sample_kind": measured.get("sample_kind"),
        "competition_effect": object_of(measured.get("by_competition")).get(competition or ""),
        "decision": measured.get("decision"),
    }


class ResearchView:
    def __init__(self, store: ReadStore) -> None:
        self.store = store
        self._matrix = lru_cache(maxsize=5)(self._load_matrix)

    def _load_matrix(self, key: str) -> dict[str, Any]:
        with self.store.snapshot() as db:
            row = db.get(ResearchRow, key)
            if row is None or row.kind != "factor_accountability":
                raise NotFound("Factor matrix not found")
            return dict(row.data)

    def _source(self, key: str | None) -> tuple[str | None, dict[str, Any], tuple[Any, ...]]:
        with self.store.snapshot() as db:
            # Load only the resolved key before using the immutable artifact cache.
            if key:
                record = get_matrix(db, key)
                matrix_id = record.key if record else None
            else:
                matrix_id = db.scalar(
                    select(ResearchRow.key)
                    .where(
                        ResearchRow.kind == "factor_accountability",
                    )
                    .order_by(ResearchRow.created_at.desc(), ResearchRow.key.desc())
                    .limit(1)
                )
            definitions = validated_factors(db, datetime.now(UTC))
        return matrix_id, self._matrix(matrix_id) if matrix_id else {}, definitions

    def factors(self, opts: FactorQuery) -> dict[str, Any]:
        key, matrix, discovered = self._source(opts.model)
        human = {name for name, *_ in factor_entries()}
        inventory = matrix.get("factors") or [
            dict(
                zip(
                    ("id", "source", "field", "use", "definition", "applicability"),
                    entry,
                    strict=True,
                )
            )
            for entry in factor_entries(discovered)
        ]
        registry = {
            name: (source, field, use, definition, applicability)
            for name, source, field, use, definition, applicability in factor_entries(discovered)
        }
        if not opts.model:
            seen = {row["id"] for row in inventory}
            inventory = [
                *inventory,
                *[
                    dict(
                        zip(
                            ("id", "source", "field", "use", "definition", "applicability"),
                            (name, *entry),
                            strict=True,
                        )
                    )
                    for name, entry in registry.items()
                    if name not in seen
                ],
            ]
        targets = {
            name: data.get("adaptive", {})
            for name, data in object_of(matrix.get("targets")).items()
        }
        measurements = object_of(targets.get(opts.target, {}).get("factors"))
        all_rows = [
            summarize_factor(
                entry | {"origin": "human" if entry["id"] in human else "autonomous"},
                object_of(measurements.get(entry["id"])),
                opts.competition,
            )
            for entry in inventory
        ]
        matches = [
            entry
            for entry in all_rows
            if (
                not opts.q.strip()
                or opts.q.casefold().strip()
                in " ".join(
                    str(entry.get(field, "")) for field in ("id", "definition", "source")
                ).casefold()
            )
            and (
                opts.state is None
                or opts.state == "consumed"
                and entry["consumed"] is True
                or opts.state == "available"
                and entry["available"] is True
                or opts.state == "missing"
                and entry["available"] is False
                or opts.state == entry["origin"]
            )
        ]
        if opts.sort in {"observed", "missing", "features", "loss_delta"}:
            matches.sort(
                key=lambda row: (row[opts.sort] is not None, row[opts.sort] or 0, row["id"]),
                reverse=opts.direction == "desc",
            )
        else:
            matches.sort(
                key=lambda row: row["id"], reverse=opts.sort == "id" and opts.direction == "desc"
            )
        heat = {
            name: [
                entry_id
                for entry_id, value in object_of(item.get("factors")).items()
                if value.get("consumed")
            ]
            for name, item in targets.items()
        }
        return {
            "key": key,
            "dataset": matrix.get("dataset"),
            "target": opts.target,
            "page": slice_of(matches, opts).model_dump(mode="json"),
            "registry": {
                "total": len(inventory),
                "human": sum(row["id"] in human for row in inventory),
                "autonomous": sum(row["id"] not in human for row in inventory),
            },
            "targets": {name: target_meta(target) for name, target in targets.items()},
            "heatmap": heat,
            "factor_ids": [row["id"] for row in inventory],
        }

    def factor(self, key: str, opts: FactorQuery) -> dict[str, Any]:
        matrix_id, matrix, discovered = self._source(opts.model)
        definition = next((row for row in matrix.get("factors", ()) if row["id"] == key), None)
        if definition is None:
            candidate = next(
                (entry for entry in factor_entries(discovered) if entry[0] == key), None
            )
            if candidate is None:
                raise NotFound("Factor not found")
            definition = dict(
                zip(
                    ("id", "source", "field", "use", "definition", "applicability"),
                    candidate,
                    strict=True,
                )
            )
        history_sql = text("""
            SELECT a.key, a.created_at, a.data ->> 'dataset' AS dataset,
                   target.value -> 'adaptive' -> 'factors' -> :factor AS measurement,
                   m.data -> 'metrics' ->> 'model_version' AS version
            FROM football.research a
            CROSS JOIN LATERAL jsonb_each(a.data -> 'targets') target
            LEFT JOIN football.research m ON m.key = ('factor-challenger:' || (a.data ->>
                'dataset'))
            WHERE a.kind = 'factor_accountability' AND target.key = :target
            ORDER BY a.created_at DESC, a.key DESC LIMIT 40
        """)
        with self.store.snapshot() as db:
            revisions = list(
                db.execute(history_sql, {"factor": key, "target": opts.target}).mappings()
            )
        return {
            "factor": definition,
            "matrix": matrix_id,
            "target": opts.target,
            "measurements": {
                name: object_of(item.get("adaptive", {}).get("factors")).get(key)
                for name, item in matrix.get("targets", {}).items()
            },
            "history": [dict(row) for row in revisions if row["measurement"]],
        }

    def discoveries(self, opts: DiscoveryQuery) -> dict[str, Any]:
        dataset = """
            SELECT r.key AS study, r.created_at AS at, item.key AS candidate, item.value AS value,
                   item.value->>'target' AS target,
                   COALESCE(item.value->>'decision', item.value->>'status') AS state,
                   item.value->>'reexamined' = 'true' AS reexamined,
                   item.value->>'definition' AS definition
            FROM football.research r
            CROSS JOIN LATERAL (SELECT * FROM jsonb_each(r.data->'evaluated')
                                UNION ALL SELECT * FROM jsonb_each(r.data->'screened')) item
            WHERE r.kind='factor_discovery'
        """
        params = {
            "target": opts.target,
            "study": opts.study,
            "search": like(opts.q),
            "empty": not opts.q.strip(),
            "state": opts.state,
            "size": opts.size,
            "offset": opts.offset,
        }
        clause = """
            WHERE (CAST(:target AS text) IS NULL OR target=:target)
              AND (CAST(:study AS text) IS NULL OR study=:study)
              AND (CAST(:state AS text) IS NULL OR state=:state OR (:state='reexamined' AND
                  reexamined))
              AND (:empty OR definition ILIKE :search OR candidate ILIKE :search OR target ILIKE
                  :search)
        """
        column = {"state": "state", "target": "target", "definition": "definition"}.get(
            opts.sort, "at"
        )
        direction = "ASC" if opts.direction == "asc" else "DESC"
        with self.store.snapshot() as db:
            summary: dict[str, int] = dict(
                db.execute(
                    text(
                        f"SELECT state, count(*) FROM ({dataset}) candidates "
                        f"{clause} GROUP BY state"
                    ),
                    params,
                )
                .tuples()
                .all()
            )
            rows = db.execute(
                text(f"""
                SELECT study, at, candidate, target, state, definition, reexamined,
                       value -> 'training_rows' AS training_rows,
                       value -> 'coefficient' AS coefficient
                FROM ({dataset}) candidates {clause}
                ORDER BY {column} {direction}, study, candidate LIMIT :size OFFSET :offset
            """),
                params,
            ).mappings()
            runs = list(
                db.execute(
                    text("""
                SELECT key, created_at, data->>'artifact' AS artifact, data->>'archive_fixtures' AS
                    fixtures,
                       (SELECT count(*) FROM jsonb_object_keys(data->'evaluated')) AS evaluated,
                       (SELECT count(*) FROM jsonb_object_keys(data->'screened')) AS screened,
                       jsonb_array_length(data->'registered') AS registered
                FROM football.research WHERE kind='factor_discovery' ORDER BY created_at DESC LIMIT
                    40
            """)
                ).mappings()
            )
            jobs = (
                db.execute(
                    text("""
                SELECT COALESCE(state.data->>'state', job.data->>'state') AS state, count(*) AS
                    count
                FROM football.research job
                LEFT JOIN LATERAL (SELECT data FROM football.research event
                    WHERE kind='football_ai_job_state' AND data->>'job'=job.key
                    ORDER BY created_at DESC, key DESC LIMIT 1) state ON true
                WHERE job.kind='football_ai_backlog' GROUP BY 1
            """)
                )
                .tuples()
                .all()
            )
            return {
                "items": [dict(row) for row in rows],
                "total": sum(summary.values()),
                "page": opts.page,
                "size": opts.size,
                "states": summary,
                "studies": [dict(row) for row in runs],
                "queue": dict(jobs),
            }

    def discovery(self, study: str, candidate: str) -> dict[str, Any]:
        with self.store.snapshot() as db:
            row = db.get(ResearchRow, study)
            if row is None or row.kind != "factor_discovery":
                raise NotFound("Discovery study not found")
            values = object_of(row.data.get("evaluated")) | object_of(row.data.get("screened"))
            value = values.get(candidate)
            if not isinstance(value, dict):
                raise NotFound("Candidate not found")
            target, _, identifier = candidate.partition(":")
            jobs = (
                db.execute(
                    text("""
                SELECT job.key, COALESCE(state.data->>'state', job.data->>'state') AS state,
                       COALESCE(state.data->>'ready_at', job.data->>'ready_at') AS ready_at,
                       state.data->>'first_provider' AS provider, state.data->>'last_result' AS
                           result
                FROM football.research job
                LEFT JOIN LATERAL (SELECT data FROM football.research
                    WHERE kind='football_ai_job_state' AND data->>'job'=job.key
                    ORDER BY created_at DESC, key DESC LIMIT 1) state ON true
                WHERE job.kind='football_ai_backlog' AND job.data->>'archive_record'=:study
                  AND job.data->>'scope'=:target AND jsonb_exists(job.data->'fact'->'tests', :test)
                ORDER BY job.created_at DESC LIMIT 20
            """),
                    {"study": study, "target": target, "test": f"discovery_{identifier}"},
                )
                .mappings()
                .all()
            )
            reviews = []
            for job in jobs:
                review = db.get(ResearchRow, job["result"]) if job["result"] else None
                if review and review.kind == "daily_ai_research":
                    reviews.append(
                        {
                            "at": review.created_at,
                            "role": review.data.get("role"),
                            "status": review.data.get("status"),
                            "attempts": safe_json(review.data.get("attempts")),
                        }
                    )
            return {
                "study": study,
                "at": row.created_at,
                "artifact": row.data.get("artifact"),
                "candidate": candidate,
                "experiment": value,
                "jobs": [dict(job) for job in jobs],
                "reviews": reviews,
            }

    def models(self, opts: PageQuery) -> Page[dict[str, Any]]:
        with self.store.snapshot() as db:
            entries = (
                db.execute(
                    text("""
                SELECT key, created_at, data->'metrics'->>'model_version' AS version,
                       data->'models'->>'feature_schema' AS schema, data->'models'->>'data_cutoff'
                           AS cutoff,
                       data->'metrics'->>'accountability_record' AS matrix,
                           data->'metrics'->>'fixtures' AS fixtures,
                       data->'models'->>'trained_at' AS trained_at,
                       data->'metrics'->'event_provenance'->'population' AS population,
                       jsonb_typeof(data->'metrics'->'joint_goals'->'result'->'reference') =
                           'object'
                           AS has_history,
                       (SELECT MAX(jsonb_array_length(v->'names')) FROM
                           jsonb_each(data->'models'->'models') a(k,v)) AS features
                FROM football.research WHERE kind='factor_challenger' ORDER BY created_at DESC
                    LIMIT 500
            """)
                )
                .mappings()
                .all()
            )
            picked = next(
                (entry["key"] for entry in entries if entry["version"] == ADAPTIVE_MODEL_VERSION),
                None,
            )
            candidates = {}
            for league, rows in available(db, datetime.now(UTC)).items():
                for key, candidate, active in rows:
                    candidates[key] = {
                        "key": key,
                        "version": candidate.category,
                        "competition": league,
                        "state": "approved" if active else "shadow",
                        "kind": "category",
                        "features": len(candidate.fitted.names)
                        if candidate.fitted
                        else len(candidate.weights),
                        "fixtures": candidate.train + candidate.validation + candidate.test,
                    }
        values: list[dict[str, Any]] = [
            {
                "key": "reference",
                "version": REFERENCE.name,
                "schema": REFERENCE.feature_schema,
                "kind": "reference",
                "state": "reference",
                "features": None,
            }
        ]
        values += [
            dict(entry)
            | {
                "kind": "research",
                "state": "primary_research" if entry["key"] == picked else "historical",
            }
            for entry in entries
        ]
        values += list(candidates.values())
        if opts.q.strip():
            search = opts.q.strip().casefold()
            values = [
                item
                for item in values
                if (
                    search in str(item["version"]).casefold()
                    or search in str(item["key"]).casefold()
                )
            ]
        if opts.sort in {"version", "features", "state"}:
            values.sort(
                key=lambda row: (row.get(opts.sort) is not None, row.get(opts.sort) or ""),
                reverse=opts.direction == "desc",
            )
        return slice_of(values, opts)

    def model(self, key: str) -> dict[str, Any]:
        with self.store.snapshot() as db:
            if key == "reference":
                return {
                    "key": key,
                    "identity": REFERENCE.model_dump(mode="json"),
                    "method": "venue-poisson",
                    "groups": ["venue_attack_defence", "competition_strength"],
                }
            row = db.get(ResearchRow, key)
            if row is None or row.kind not in {"factor_challenger", "count_candidate"}:
                raise NotFound("Model not found")
            if row.kind == "count_candidate":
                results = db.scalars(
                    select(ResearchRow)
                    .where(
                        ResearchRow.kind == "count_performance",
                        ResearchRow.data["candidate"].astext == row.key,
                    )
                    .order_by(ResearchRow.created_at.desc())
                    .limit(10)
                ).all()
                return {
                    "key": key,
                    "created_at": row.created_at,
                    "candidate": safe_json(row.data),
                    "performance": [
                        {"at": item.created_at, "evaluation": safe_json(item.data)}
                        for item in results
                    ],
                }
            artifact, metrics = (
                object_of(row.data.get("models")),
                object_of(row.data.get("metrics")),
            )
            matrix_key = metrics.get("accountability_record")
            matrix_row = db.get(ResearchRow, matrix_key) if isinstance(matrix_key, str) else None
            matrix = matrix_row.data if matrix_row else {}
            params = {}
            for target, model in object_of(artifact.get("models")).items():
                params[target] = {
                    k: v
                    for k, v in model.items()
                    if k
                    not in {
                        "weights",
                        "names",
                        "centers",
                        "scales",
                        "missing",
                        "stumps",
                        "league_slopes",
                    }
                } | {"features": len(model.get("names", ())), "trees": len(model.get("stumps", ()))}
            return {
                "key": key,
                "created_at": row.created_at,
                "matrix": matrix_key,
                "identity": {
                    k: artifact.get(k)
                    for k in (
                        "dataset",
                        "version",
                        "trained_at",
                        "data_cutoff",
                        "feature_schema",
                        "rho",
                    )
                },
                "method": metrics.get("mode"),
                "fixtures": metrics.get("fixtures"),
                "parameters": params,
                "provenance": metrics.get("event_provenance"),
                "historical": metrics.get("joint_goals"),
                "independent": metrics.get("independent_goals"),
                "count_targets": metrics.get("counts"),
                "half_outcomes": metrics.get("half_outcomes"),
                "targets": {
                    name: target_meta(item.get("adaptive", {}))
                    for name, item in object_of(matrix.get("targets")).items()
                },
            }

    def categories(self) -> list[dict[str, Any]]:
        registry = Registry.load()
        _key, matrix, _discovered = self._source(None)
        with self.store.snapshot() as db:
            model = db.scalar(
                select(ResearchRow)
                .where(
                    ResearchRow.kind == "factor_challenger",
                    ResearchRow.data["metrics"]["model_version"].astext == ADAPTIVE_MODEL_VERSION,
                )
                .order_by(ResearchRow.created_at.desc())
                .limit(1)
            )
            bundle = object_of(model.data.get("metrics")) if model else {}
            counts = object_of(bundle.get("counts"))
            archived = db.scalar(
                select(ResearchRow)
                .where(
                    ResearchRow.kind == "factor_challenger",
                    ResearchRow.data["metrics"]["model_version"].astext == ADAPTIVE_MODEL_VERSION,
                    func.jsonb_typeof(
                        ResearchRow.data["metrics"]["joint_goals"]["result"]["reference"]
                    )
                    == "object",
                )
                .order_by(ResearchRow.created_at.desc())
                .limit(1)
            )
            archive_metrics = object_of(archived.data.get("metrics")) if archived else {}
            joint = object_of(archive_metrics.get("joint_goals"))
            archive_key = archived.key if archived else None
            candidates: Counter[str] = Counter()
            for group in available(db, datetime.now(UTC)).values():
                candidates.update(current.category for _, current, enabled in group if enabled)
        target_models = {
            name: details.get("adaptive", {}) for name, details in matrix.get("targets", {}).items()
        }
        definitions = registry.goals()
        for family in registry.thresholds:
            definitions.update(registry.count(family))
        keys = sorted(
            set(definitions)
            | set(target_models)
            | {"player_performance", "first_half", "second_half"}
        )
        shared = {
            "result": "home_goals",
            "scoreline": "home_goals",
            "both_score": "home_goals",
            "first_half": "first_half_home_goals",
            "second_half": "second_half_home_goals",
        }
        result = []
        for name in keys:
            family = definitions[name].family if name in definitions else name
            measured = shared.get(family, family)
            result.append(
                {
                    "id": name,
                    "family": family,
                    "thresholds": registry.thresholds.get(name, ()),
                    "independent": object_of(bundle.get("independent_goals")).get(name),
                    "historical": joint.get(name),
                    "historical_artifact": archive_key if name in joint else None,
                    "count": counts.get(measured),
                    "model": bundle.get("model_version") if measured in target_models else None,
                    "state": "approved"
                    if candidates[family]
                    else "research"
                    if measured in target_models
                    else "unavailable",
                    **target_meta(target_models.get(measured, {})),
                }
            )
        return result
