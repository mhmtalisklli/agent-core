# ADR 0015 — Master Agent and provider-independent communication

**Status:** Accepted by ARCH-ADDENDUM-001. Implementation is deferred.

## Boundary

The Master Agent is the sole logical owner-facing interface. It coordinates delegated tasks,
consolidates verified results, asks for approval and decides how to communicate errors and
proactive notifications. Provider adapters transport normalized envelopes. Specialized agents
emit structured results, events, errors and notification requests to orchestration. They do not
hold transport credentials, choose destinations or send owner messages.

The existing loopback API remains available for TASK-003, local diagnostics and integration
tests. In the owner-facing design, channel handlers call the Master Agent, which invokes the
internal application services through typed and authorized commands. A future web owner interface
uses the same entry point.

## Transport and persistence

The planned `CommunicationProvider` interface receives normalized inbound envelopes, sends
outbound envelopes and exposes delivery results. Provider-specific update cursors and recipient
identifiers remain adapter metadata. Envelopes carry direction, provider and account, external
message identifier where available, canonical conversation and correlation IDs, operator identity,
timestamps, content parts, attachment references and approval references where relevant.
Provider and LLM adapters are independent. Telegram is first, with possible WhatsApp, Discord,
email and web adapters later.

Persist canonical conversations and authorized message history, operator bindings, inbound
deduplication keys, polling cursors, an outbound notification outbox, and delivery attempts.
Accept an inbound update and its cursor transactionally before requesting the next Telegram
offset. Deduplicate by provider account and update ID. Record only minimal deduplication metadata
for rejected updates. Business commands use independent idempotency keys derived from the inbox
record, so reinvocation after a crash does not repeat a submission or decision.

Commit outbound intents durably before delivery. Apply configured preferences and priority,
bounded retries with provider rate-limit delays, and delivery states such as pending, sending,
sent, failed and delivery-unknown. Recover interrupted delivery leases after restart. A provider
may accept a message before its acknowledgement is committed locally, so duplicate-free delivery
requires provider support. Record ambiguous results explicitly. Reconcile persistent execution
states with notification intents so a committed terminal run can still generate a notification
after a restart.

Store attachments as authorized artifact references. Validate type, size and access before
delivery. Resolve interactive approvals to opaque, expiring action identifiers linked to the
authorized actor, recipient, run and approval scope. Validate callbacks even when invoked from
a displayed button. Use the existing idempotent approval service and audit the decision.

## Telegram and local operation

Use outbound HTTPS and Telegram Bot API `getUpdates` long polling, with one poller per bot
account. This requires no public IP, webhook endpoint, port forwarding or paid hosting.
The local host must stay powered on, awake and connected to process messages. On startup,
resume from the durable cursor and process pending outbox items. The provider may expire
undelivered updates while the host is offline. Keep credentials outside version control and
redact request URLs, headers, message contents and file contents from logs.
[Telegram Bot API documentation](https://core.telegram.org/bots/api#getupdates)

Allow only explicitly registered Telegram user and chat ID pairs in private conversations by
default. Reject unknown senders, groups, forwarded identity claims and unauthorized callbacks.
Treat text, attachments and any model interpretation as untrusted. Authorize typed capabilities
before execution. No arbitrary shell or code execution, betting or payment execution. Destructive
actions, paid services and deployment require explicit approval.

## Master Agent behavior

Provide Turkish conversation with durable context, delegation, execution and agent status,
report retrieval, notifications, approvals, cost and usage, error summaries, and authorized
configuration operations. Offer deterministic commands for these operations so they can work when
a model is unavailable. An LLM may interpret intent or draft a summary. It cannot grant access,
invent results or mark work complete. Read execution records to substantiate statuses and report
unknown usage as unknown.

TASK-003 already exposes typed payloads, run and correlation IDs, state transitions, approval
records, classified errors and provider usage records. The internal submission service accepts a
canonical actor and correlation identifier supplied by a trusted caller. These provide inputs to the Master Agent.
Conversation IDs, operator mapping, artifact storage and durable notification intents belong to
the future communication layer. See the [implementation backlog](../tasks/ARCH-ADDENDUM-001.md).
