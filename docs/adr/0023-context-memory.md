# ADR 0023 — Context and conversation memory

Bound the history window and pass only a few recent operator messages to local inference.
Resolve run references from persisted owner conversation links or authorized run queries.
Store model metadata separately from chat payloads. Model knowledge, caches, external
retrieval and cross-operator context are outside the authorization boundary.
