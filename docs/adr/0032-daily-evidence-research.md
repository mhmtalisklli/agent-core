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

TASK-013 keeps this decision and uses an explicitly confirmed, recently
refreshed secondary kickoff when the primary refresh is unavailable. The
independent audit reconstructs point-in-time features and any count forecasts
from the same cutoff. Settlement only reads positively audited snapshots and
deduplicates the original pre-match record. Count challengers compare against
their own reference distributions on disjoint chronological windows and on
settled shadow matches before prompting the owner. See the
[operational statistical review](../football/research/task-013.md).
