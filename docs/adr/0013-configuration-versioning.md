# ADR 0013 — Versioning and reproducibility

Store graph and agent configuration snapshots with each run. Schema, callable, prompt,
model and router references identify trusted versions. Retain old implementations when
changing a version. An unavailable reference fails the run with a stable error code.
The snapshot preserves configuration, while behavioral reproduction still depends on
retaining the code and dependencies under those identifiers. Legacy runs without graph
snapshots cannot be resumed safely.
