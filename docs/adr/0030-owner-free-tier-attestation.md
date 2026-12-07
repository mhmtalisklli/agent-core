# ADR 0030 — Key-bound free account attestation

For approved exact Gemini and Groq model IDs, an existing free account can be
attested by the owner. Persist the method, provider, credential fingerprint,
local key scope and expiry in a private file. Require renewal after 30 days and
invalidate on key change, scope mismatch or revocation. OpenRouter retains its
independent API verification. The owner method does not independently guarantee
billing state. A provider-side plan change that reuses the same key can escape
detection, so routes remain synthetic-only and capped. Model Research reports
verification changes and expiry warnings before renewal is required.
