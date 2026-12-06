# ADR 0022 — Typed LLM intent interpretation

Interpret natural language in a bounded worker. The model proposes a typed intent; the
existing Master Agent verifies capabilities, current owner scope and execution schema.
Require explicit source text and validated arguments for writes. Operational outputs are
rendered deterministically and sensitive decisions remain in their existing paths.
