# ADR 0017 — Canonical operators and capabilities

Local provisioning connects a trusted provider account and an exact private sender/recipient
pair to a canonical operator and conversation. Display names are presentation only.
Capabilities and workflow allowlists default to empty. A canonical owner ID is persisted
with runs submitted through Master Agent. Existing loopback runs remain available via the
internal diagnostics API and are outside owner-scoped communication queries.

The runtime role has read access to identities and private bindings. Provisioning requires
separate local credentials. Approval actions use opaque expiring identifiers linked to the
operator, conversation, run and approval. A provider update or callback cannot grant capabilities.
