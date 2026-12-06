# ADR 0007 — Human approval and idempotency

Put the LangGraph interrupt before processing. Create one approval per run. Record
the operator decision and re-queue the run atomically. Serialize concurrent decisions
with a row lock. An identical decision is idempotent and a conflicting decision returns 409.
