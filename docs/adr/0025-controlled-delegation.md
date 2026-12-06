# ADR 0025 — Controlled delegation

Accepted for TASK-007. Master Agent receives an explicit batch of one to three
structured tasks and checks the submitting operator and each workflow allowlist
entry. Agent, version, limits, output contracts and completion criteria come from
registered workflow definitions. Each plan is stored with its child workflow run;
the inbound request is the parent identity and all children share the correlation ID.
An entire batch commits or rolls back in one database transaction. Indexed child
idempotency keys and immutable plan comparisons prevent accidental replay or
expansion. Existing approval nodes, execution audits and notifications remain in
effect. Children are independent and there is no recursive or cross-child graph.
