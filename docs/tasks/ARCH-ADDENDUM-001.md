# Master Agent and communications backlog

The architecture is accepted. The following work is proposed for subsequent tasks and is
outside TASK-003 implementation.

| Order | Work item | Acceptance and dependencies |
|---|---|---|
| 1 | Communication contracts and fake provider | Define inbound and outbound messages, attachment references, delivery results, conversation and correlation IDs, and provider account namespaces. Bind actors to permissions with default deny. Unit test against a fake transport. |
| 2 | Durable inbox and conversation store | Add migrations for inbox, conversations, messages, bindings and cursors. Transactionally store accepted updates and cursor progression. Replay duplicates and crash-before-ack scenarios in PostgreSQL tests. Protect content with explicit access and retention rules. |
| 3 | Deterministic Master Agent | Implement one authorized command router for status, delegation, report retrieval, approvals, usage, errors and approved configuration operations. Derive results from existing services. Verify Turkish responses and commands with the LLM unavailable. |
| 4 | Durable notification delivery | Add outbox, priorities, preferences, delivery leases and bounded retries. Reconcile committed run transitions with notification intents. Validate restarts, ambiguous provider delivery, rate limits and notification ordering. |
| 5 | Telegram long polling adapter | Require a private allowlisted user/chat pair, validate callbacks, store the cursor safely and redact secrets. Use outbound HTTPS only. Exercise provider errors through mocks before a controlled local bot test. |
| 6 | Report attachments and approval UX | Use authorized artifact references, bounded sizes and safe filenames. Resolve expiring opaque approval callbacks to one actor, destination and decision scope. Test replay, expiry and access denial. |
| 7 | Optional Turkish natural-language interpretation | Feed only authorized context to a configured model. Validate intents with the deterministic router, confirm sensitive operations and ground all status summaries in verified records. Keep deterministic operation independent. |
| 8 | Operational readiness and future adapters | Document local uptime, offline update gaps, restart, token rotation, data retention and operator audit. Add another adapter only after common contracts pass fake-provider and Telegram tests. |
