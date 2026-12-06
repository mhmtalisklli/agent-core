# ADR 0012 — Retry and recovery

Store the retryability decision and UTC retry deadline with each failed attempt. Reuse
them across restart. Interrupted attempts consume budget. The single worker reacquires
its PostgreSQL lock on a transient database error with bounded backoff. Timeout enforcement
is cooperative. Execution may repeat after a crash before result persistence, so external
effects require explicit idempotency.
