# ADR 0027 — Durable scheduler

Keep schedule definitions in reviewed local TOML. PostgreSQL owns mutable
state, occurrence claims and audit events. Serialize claims and control under a
transaction advisory lock. Insert the occurrence and its regular workflow
submission in one transaction. Keep one occurrence active per schedule and bound
catch-up, retries and runtime. Release durable notifications only from verified
persisted observations through the existing Master Agent outbox.
