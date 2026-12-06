# ADR 0019 — Telegram polling and delivery

Use direct asynchronous HTTPX Bot API calls from a transport adapter. Start a long-poll
future independently of command processing and outbound work. The account's PostgreSQL
advisory lock covers both paths. A later polling request acknowledges only offsets already
committed with the inbox cursor. After six days without a persisted update, omit the old
offset and derive a new epoch to prevent old update identifiers from colliding.

Use private text and inline callbacks. Send callback acknowledgements after inbox commit;
they do not assert that a decision succeeded. Bind callbacks to the stored provider message
and existing authorized action. Remove obsolete buttons after sending a verified decision
reply, with no ability for markup failure to reverse the result.

Deliver plain text bounded by UTF-16 units. Treat explicit rate limits and failures known
to occur before transmission as retryable. Treat server errors, timeouts after a possible
write and missing acknowledgements as ambiguous. Durable outbox recovery does not replay
those outcomes. Telegram retains pending updates for at most 24 hours.
[Telegram Bot API](https://core.telegram.org/bots/api#getupdates)
