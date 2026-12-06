# ADR 0006 — Execution state

Validate run state transitions in the service. Protect submission with a unique
idempotency key and single-worker ownership with a PostgreSQL advisory lock.
Persist attempts and reuse successful results during reconciliation. Interrupted
attempts consume the configured retry budget. Deterministic replay is the supported case.
