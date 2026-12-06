# TASK-004 — Master Agent and persistent communication

Implemented the Turkish deterministic Master Agent, private operator provisioning, scoped
workflow/approval commands, bounded history, durable inbox/cursor and outbox/attempts,
event-backed notifications and typed interactive actions. Migration 0003 persists these
records, and existing workflows run through the approved RunService. The local mock demo
uses a restricted runtime role after provisioning.

See the [command reference](../communication/commands.md), [architecture diagram](../communication/architecture.md),
and [mock walkthrough](../communication/mock-demo.md). Inbox retry is bounded; sending claims
abandoned at restart are classified as unknown. Communication tables have no automatic purge.
The demo uses the same mock transport object while recreating the application, so provider
data and database storage remain independent.

Telegram long polling is planned for TASK-005 after architecture review. Trusted natural-language
intent interpretation is planned for TASK-006. Report artifacts have typed metadata only.
No web owner interface, paid services, scheduler, automated deployment or external sending is included.
