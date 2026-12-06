# ADR 0024 — Model data classification

Accepted for TASK-007. Trusted callers assign public, synthetic, internal, private or
secret classification. Telegram requests are private and never carry prior message
text into a provider request. Local context uses the count of recent run links; actual
references are resolved from owned durable records. External sharing defaults to deny.
A reviewed route may permit synthetic data or explicitly approved public data.
The adapter checks classification again before transport. Pricing and account checks
are separate from data-sharing approval.
