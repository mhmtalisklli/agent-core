# ADR 0031 — Separate archived inference from prospective evidence

Use one immutable research ledger and keep all models deterministic and
competition-specific. Distinguish archival convenience from the actual
observation timestamp and use conservative date batching. Fix chronological
training, validation and final evaluation boundaries before comparing models.
Use source corroboration to extend missing supported fields without replacing a
conflicting result. Never promote or rewrite a model or prediction from an audit.
