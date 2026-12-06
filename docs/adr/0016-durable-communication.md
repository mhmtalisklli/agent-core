# ADR 0016 — Durable inbox and outbox

Use PostgreSQL tables and an account-scoped advisory lock. Store the provider cursor with
each inbound receipt in one transaction. Deduplicate by account and external update ID.
Workflow submissions carry inbox-derived idempotency keys. Approval and cancellation use
the existing idempotent services. The reply and inbox completion commit atomically.

Cap command and delivery attempts at three. On restart, requeue interrupted inbox claims
that have budget. Mark abandoned outbound claims as delivery-unknown, because the attempt
might already have reached the provider. Retry only temporary failures with persisted backoff
and provider rate limits. Respect stable execution event keys for notifications. Delivery
acceptance is not a read receipt. Transport implementations must return cursor-ordered
envelopes and preserve valid cursor metadata when message content is malformed.
