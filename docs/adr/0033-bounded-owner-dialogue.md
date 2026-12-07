# Bounded private Master Agent dialogue

The owner channel passes ordinary prose to a local conversational planner with a
typed read-only catalog. The planner may issue up to five distinct reads across
three model rounds and 50 seconds. It receives scoped evidence, compact recent
history and bounded summaries of previous tool topics. The router enforces
private processing and existing quotas. Deterministic commands, callbacks and
typed workflow submissions retain their existing authorization paths.

A catalog listing is advisory. Current owner authorization is checked at tool
execution, before outbox enqueue and at delivery for all contributing scopes.
Model proposals cannot load code, run SQL or mutate subscriptions. Verified
service responses are retained as fallbacks. Numeric grounding checks catch
unsupported numbers; they are not a general semantic fact checker. Read tool
names are stored as metadata with the delivered answer. Model request count,
latency and outcome stay in the existing model ledger.

Condition watches are explicit registrations, are bound to the authorized
conversation and expire in seven days. Supported command arguments are
`acquisition`, `evaluation`, `recovery` and `coverage <count>`. Use `/watch` to list,
`/watch <condition>` to register and `/unwatch <condition>` to cancel.
Acquisition refers to the next verified successful ingestion batch, not
completion of all historical data. Coverage counts distinct current-season
PitchAPI matches with observed statistics across configured competitions. Unknown
targets are rejected.

The existing concise audited match report remains the scheduled output of the
08:00 research workflow. Tools do not write or regenerate football predictions.

Use `/style concise`, `/style balanced` or `/style detailed` to persist an
explicit response-length preference independently of notification priority.
Statements in ordinary messages are never elevated to standing instructions.
