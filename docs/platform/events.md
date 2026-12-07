# Platform events and notifications

Scheduler transitions, health observations, catalog changes and evaluation
outcomes have durable typed categories and deterministic event keys. Existing
workflow events remain the execution audit trail. Scheduled runs use a bounded
event projection and never launch follow-on runs from notifications.

The communication worker projects each eligible event into its existing outbox.
The Master Agent renders severity and verified run links and attaches an
authorized completed evaluation report. Active identity, run capability and
notification preferences are checked before delivery. An event key is used to
deduplicate the same account's durable outbox record across restart.

Routine healthy samples produce no notification. A previously degraded state
must be observed healthy before a recovery is emitted. Repeated degradation is
subject to a configurable cooldown. Catalog discovery and price changes use
observed normalized fields; scheduled digests can be requested in local config.
A regression alert needs successful results on the same dataset slice, model,
provider and revision. No event triggers a recursive schedule.
