# ADR 0029 — Football as an isolated observation domain

Football uses an opt-in managed-service extension and append-only PostgreSQL
observations under its own schema. The generic agent and workflow registries
load additional definitions without extending the executor. Provenance and
observation time are never inferred from a later dataset. A source may be
available for an archive and unavailable for the current season. Report both
states and leave unsupported values null.
