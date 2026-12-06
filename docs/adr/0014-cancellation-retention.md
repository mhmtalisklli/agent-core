# ADR 0014 — Cancellation and retention

Cancel queued and waiting runs immediately. Record a request for running work and acknowledge
cancellation after the current operation stops. Record transitions and operator actions
in an append-only runtime audit table.

Preview terminal runs whose last transition predates the configured cutoff. Future cleanup
must reconcile checkpoint threads keyed by run UUID and order deletion of attempts, approvals,
provider usage, and audit rows before their run row. It must also address idempotency-key reuse,
checkpoint namespaces, and authorization. TASK-003 performs no deletion.
