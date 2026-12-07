# Platform scheduler

In managed local mode, create the protected `.agentcore/platform.env` with
`AGENTCORE_SCHEDULER_ENABLED=true` and restart the service. PostgreSQL migration
0007 must be applied by the database owner using the local setup command first.
The default schedule catalog is `config/platform/schedules.toml`. Set
`AGENTCORE_SCHEDULER_CATALOG` to a reviewed local alternative if needed.

Each schedule has exactly one five-field cron expression, fixed interval, or
timezone-aware one-time timestamp. Defaults use Europe/Istanbul. Store UTC in
PostgreSQL and render control timestamps in the schedule timezone. The bundled
defaults are health every five minutes, research daily at 08:00 and evaluation
Mondays at 09:00. Cron uses wall-clock time and croniter's DST behavior.

A transaction-level PostgreSQL advisory lock serializes scheduler claims and
controls. The scheduler writes a UUID derived from the schedule and UTC due
instant, an occurrence attempt, and the ordinary workflow submission together.
Restarting retains schedule controls and run leases. Priority orders due
submissions. The workflow worker continues using its existing claim policy.
Run-once controls use the persisted communication inbox ID for replay safety.

`skip` discards stale occurrences outside the grace period, `latest` coalesces
missed occurrences, and `catch_up` releases one at a time after the previous
occurrence settles. Only the latest ten missed occurrences are retained by
default. Tune `catch_up_limit` in the local catalog. The deadline requests existing cooperative cancellation
for the linked workflow. Node timeouts remain the forced per-node bound.
A failed workflow can retry at most three attempts. Each attempt has a
deterministic idempotency key and uses the same occurrence correlation.

Only a unique active operator bound to the configured Telegram account may
control schedules. Pausing stops due launches and a manual Run Now can still
launch a locally enabled template. Removed schedules retain their audit
records. Scheduler, execution and communication have separate lifecycles.
A missing or ambiguous binding disables autonomous submission.

Use `schedule list`, `schedule run <id>`, `schedule pause <id>` and
`schedule resume <id>` under `.venv/bin/python -m agentcore.local.cli` for local
operations. Telegram exposes `/schedules`, `/schedule <id>`, `/schedulepause
<id>`, `/scheduleresume <id>` and `/runnow <id>`. Telegram cannot edit
expressions or provision new workflows.
