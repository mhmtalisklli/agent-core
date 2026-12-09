# ADR 0043 — Inference efficiency and premium budget preparation

Accepted for implementation under TASK-018.1. Live inference remains FREE_ONLY.

Use deterministic database and statistical operations for verified evidence and forecast settlement.
Model calls select and interpret relevant methods. Background reviews receive compact task-specific
schemas and approved method descriptions. Settlement evidence from restricted providers remains
local. Validated shareable research may be reused for the same authorized operator and identical
evidence, task, model revision, configuration and prompt/schema identity. Active request locks
prevent duplicate execution across workers. Cache entries expire after seven days and are validated
again before reuse. Private messages and restricted prompts are ineligible.

The existing router records measured tokens, observed cost, task purpose and safe failure codes.
Identical fallback routes are excluded. A repeated invalid result opens a circuit for its specific
model and task, with one concurrent recovery probe after the cooldown. The supported read-only
Master tools run once per plan. The workflow registry rejects cyclic graphs and the worker
enforces wall-clock timeouts. Persistent research progress and token counters bound unattended
duplicate processing. Free quota checks retain measured capacity for the morning workload.

Premium budget tests exercise an isolated adapter boundary through the existing PostgreSQL event
ledger. Reservation, dispatch claim, reconciliation and emergency stop serialize on the same
transaction lock. Default trial bounds are USD 10 total, USD 1 per UTC day and USD 0.10 per task.
Rate and fixed charges include separately capped reasoning, provider overhead and a surcharge
margin. Actual cost and missing costs have distinct accounting states. An unresolved dispatch keeps
its full reserved amount after restart. The authorized local dashboard can stop new premium work.
An already dispatched request may still bill. An amount above the reservation trips the emergency
stop and records the provider charge.

Later activation requires owner review of the completed controls and explicit approval of a
time-limited experiment, exact provider/model allowlist, quotation source and scopes. A follow-up
change must register a reviewed paid adapter through this ledger, add separate hidden local
credential onboarding and verify the provider account's minimum fees, maximum price filters and
hard output/reasoning caps. Any future paid route must remain separate from free fallback.
Run the no-dispatch approval tests and verify the kill switch before enabling that experiment.
This release includes no premium key command, credential slot or live paid provider route.
