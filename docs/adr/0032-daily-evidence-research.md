# ADR 0032 — Immutable local daily football research

Status: accepted for TASK-011.

Use a fixed local-day cutoff and the existing append-only football evidence
store. Run deterministic generation followed by permission-separated audit
before Master Agent publishes. Keep settlement, retrospective experiments and
synthetic accounting separate from prospective records. Persist independent
category metrics. Scope actual use to reviewed labels and source permissions.

Retain the existing prediction versions as the rollback baseline. A registered
challenger may evaluate a dataset once per configuration fingerprint. Promotion
requires owner review and sufficient prospective evidence. No schema migration,
remote execution, financial action or automatic model reassignment is required.
